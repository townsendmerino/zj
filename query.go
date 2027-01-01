package zj

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

type rootTableEntry struct {
	hash uint32
	slot int16
	key  string
}

// Query represents a compiled, immutable, goroutine-safe jq-compatible filter, projection,
// and vectorized aggregation pipeline.
type Query struct {
	src               string
	stages            []stage
	elemSubQuery      *Query           // pre-compiled immutable sub-pipeline for top-level `[...]` with leading `.[]`
	rootKeys          []string         // deduplicated root object keys referenced across record stages
	rootKeyIdx        map[string]int   // key -> slot index 0..len(rootKeys)-1 (<= 64)
	rootTable         []rootTableEntry // flat open-addressed O(1) root key table (power-of-2 size)
	rootMask          uint32
	rootLenMask       uint64 // bit L set when at least one root key has len == L (< 64)
	wantMask          uint64 // (1<<len(rootKeys))-1 bitmask of all bound root slots
	filterSlot        uint64 // bitmask of root slots required by a leading select(...) stage
	maxDollarCol      int    // highest 0-based $N column index referenced on root (-1 if none)
	hasLongRootKey    bool   // true if any root key has len >= 64
	hasUnboundRootKey bool   // true if > 64 distinct root keys exist
	hasLeadSel        bool   // stages[0] is stageSelect depending only on root slots
	hasAgg            bool   // pipeline includes an aggregation / group_by / sort_by / reverse / limit reducer
	csvNeedsRoot      bool   // true if any stage or terminal output inspects whole-row identity `.` on CSV/TSV inputs
}

type stageKind uint8

const (
	stageExpr stageKind = iota
	stageSelect
	stageIter // .[]
	stageFormatTSV
	stageFormatCSV
	stageAgg     // terminal count / sum / avg / min / max / p50 / p95 / p99
	stageGroupBy // group_by(expr) [| map_agg_obj]
	stageSortBy  // sort_by(expr) / rsort_by(expr)
	stageReverse // reverse
	stageLimit   // limit(N) / head(N)
)

type stage struct {
	kind            stageKind
	expr            *exprNode // also holds fused exprArray when stageFormatTSV / stageFormatCSV follows [...]
	aggSpecs        []aggFieldSpec
	distinctAggArgs []*exprNode
	aggSingle       aggOp
	aggExpr         *exprNode
	sortDesc        bool
	limitN          int
}

type aggOp uint8

const (
	aggNone aggOp = iota
	aggCount
	aggSum
	aggAvg
	aggMin
	aggMax
	aggQuantile
	aggGroupKey
)

type aggFieldSpec struct {
	outKey         string
	prefix         []byte // pre-baked `{"outKey":` or `,"outKey":`
	op             aggOp
	arg            *exprNode
	quantile       float64
	argGroup       int16 // index into stage.distinctAggArgs (-1 if arg == nil)
	quantileLeader int16 // index of earlier aggQuantile sharing identical arg (-1 if leader/non-quantile)
}

type exprKind uint8

const (
	exprIdentity exprKind = iota
	exprLiteral
	exprPath
	exprPipe
	exprBinary
	exprNeg
	exprNot
	exprCall1
	exprObject
	exprArray
)

type binOp uint8

const (
	opNone binOp = iota
	opEq
	opNe
	opLt
	opLe
	opGt
	opGe
	opAdd
	opSub
	opMul
	opDiv
	opAlt
	opAnd
	opOr
)

type builtinFn uint8

const (
	fnUnknown builtinFn = iota
	fnType
	fnLength
	fnKeys
	fnHas
	fnContains
	fnStartsWith
	fnEndsWith
	fnToNumber
	fnToString
)

type pathStep struct {
	key     string
	idx     int
	isIndex bool
	isIter  bool
	col1    int
}

type objFieldExpr struct {
	key    string
	prefix []byte // pre-baked `{"key":` (field 0) or `,"key":` (field > 0)
	expr   *exprNode
}

type exprNode struct {
	kind      exprKind
	opCode    binOp
	fnCode    builtinFn
	hasLitInt bool
	rootSlot  int
	litInt    int64
	lit       Value
	steps     []pathStep
	op        string
	fnName    string
	left      *exprNode
	right     *exprNode
	arg       *exprNode
	obj       []objFieldExpr
	arr       []*exprNode
}

func makeFieldPrefix(first bool, key string) []byte {
	buf := make([]byte, 0, len(key)+4)
	if first {
		buf = append(buf, '{')
	} else {
		buf = append(buf, ',')
	}
	buf = appendQuotedJSONString(buf, []byte(key))
	buf = append(buf, ':')
	return buf
}

func bakeObjectPrefixes(fields []objFieldExpr) {
	for i := range fields {
		fields[i].prefix = makeFieldPrefix(i == 0, fields[i].key)
	}
}

func bakeAggSpecs(st *stage) {
	st.distinctAggArgs = st.distinctAggArgs[:0]
	for i := range st.aggSpecs {
		sp := &st.aggSpecs[i]
		sp.prefix = makeFieldPrefix(i == 0, sp.outKey)
		sp.argGroup = -1
		sp.quantileLeader = -1
		if sp.arg != nil && sp.op != aggGroupKey {
			found := -1
			for g, existing := range st.distinctAggArgs {
				if exprEqual(existing, sp.arg) {
					found = g
					break
				}
			}
			if found < 0 {
				found = len(st.distinctAggArgs)
				st.distinctAggArgs = append(st.distinctAggArgs, sp.arg)
			}
			sp.argGroup = int16(found)
		}
		if sp.op == aggQuantile {
			for prev := 0; prev < i; prev++ {
				if st.aggSpecs[prev].op == aggQuantile && st.aggSpecs[prev].quantileLeader < 0 && exprEqual(st.aggSpecs[prev].arg, sp.arg) {
					sp.quantileLeader = int16(prev)
					break
				}
			}
		}
	}
}

func exprEqual(a, b *exprNode) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil || a.kind != b.kind || a.opCode != b.opCode || a.fnCode != b.fnCode {
		return false
	}
	switch a.kind {
	case exprIdentity:
		return true
	case exprLiteral:
		return valuesEqual(a.lit, b.lit)
	case exprPath:
		return slices.Equal(a.steps, b.steps)
	case exprPipe, exprBinary:
		return exprEqual(a.left, b.left) && exprEqual(a.right, b.right)
	case exprNeg, exprNot, exprCall1:
		return a.fnName == b.fnName && exprEqual(a.arg, b.arg)
	case exprObject:
		if len(a.obj) != len(b.obj) {
			return false
		}
		for i := range a.obj {
			if a.obj[i].key != b.obj[i].key || !exprEqual(a.obj[i].expr, b.obj[i].expr) {
				return false
			}
		}
		return true
	case exprArray:
		if len(a.arr) != len(b.arr) {
			return false
		}
		for i := range a.arr {
			if !exprEqual(a.arr[i], b.arr[i]) {
				return false
			}
		}
		return true
	}
	return false
}

// Compile parses and optimizes a jq-compatible query expression into a reusable *Query.
func Compile(query string) (*Query, error) {
	s := strings.TrimSpace(query)
	if s == "" {
		s = "."
	}
	toks, err := lexQuery(s)
	if err != nil {
		return nil, err
	}
	p := &qParser{toks: toks}
	stages, err := p.parsePipeline()
	if err != nil {
		return nil, err
	}
	if p.peek().typ != tokEOF {
		return nil, fmt.Errorf("%w: unexpected token %q", ErrSyntax, p.peek().val)
	}

	q := &Query{
		src:          s,
		stages:       stages,
		rootKeyIdx:   make(map[string]int),
		maxDollarCol: -1,
	}
	q.finalizeBindings()
	if err := validateStages(q.stages); err != nil {
		return nil, err
	}
	if len(q.stages) > 0 && q.stages[0].kind == stageIter {
		sub := &Query{
			src:          s,
			stages:       cloneStages(q.stages[1:]),
			rootKeyIdx:   make(map[string]int),
			maxDollarCol: -1,
		}
		sub.finalizeBindings()
		q.elemSubQuery = sub
	}
	return q, nil
}

func (q *Query) finalizeBindings() {
	q.maxDollarCol = -1
	for i := 0; i < len(q.stages); i++ {
		st := &q.stages[i]
		if st.kind == stageAgg || st.kind == stageGroupBy || st.kind == stageSortBy || st.kind == stageReverse || st.kind == stageLimit {
			q.hasAgg = true
		}
		if i > 0 && q.stages[i-1].kind == stageGroupBy && st.kind == stageExpr && st.expr != nil && st.expr.kind == exprObject {
			if specs, ok := tryExtractGroupAggObject(st.expr, q.stages[i-1].expr); ok {
				q.stages[i-1].aggSpecs = specs
				q.stages = slices.Delete(q.stages, i, i+1)
				i--
				continue
			}
		}
		// Compile-time stage fusion: `[e1, e2, ...] | @tsv` and `[e1, e2, ...] | @csv`!
		if i > 0 && (st.kind == stageFormatTSV || st.kind == stageFormatCSV) && st.expr == nil &&
			q.stages[i-1].kind == stageExpr && q.stages[i-1].expr != nil && q.stages[i-1].expr.kind == exprArray {
			st.expr = q.stages[i-1].expr
			q.stages = slices.Delete(q.stages, i-1, i)
			i--
			continue
		}
	}

	for i := range q.stages {
		st := &q.stages[i]
		if st.kind == stageAgg || st.kind == stageGroupBy {
			bakeAggSpecs(st)
		}
	}

	for i := range q.stages {
		st := &q.stages[i]
		if st.kind == stageIter || st.kind == stageGroupBy || st.kind == stageAgg {
			if st.kind == stageGroupBy || st.kind == stageAgg {
				q.bindRootSlots(st.expr)
				q.bindRootSlots(st.aggExpr)
				for j := range st.aggSpecs {
					q.bindRootSlots(st.aggSpecs[j].arg)
				}
			}
			break
		}
		if st.kind == stageExpr || st.kind == stageFormatTSV || st.kind == stageFormatCSV {
			q.bindRootSlots(st.expr)
			break
		}
		q.bindRootSlots(st.expr)
	}

	if k := len(q.rootKeys); k > 0 {
		if k == 64 {
			q.wantMask = ^uint64(0)
		} else {
			q.wantMask = (uint64(1) << uint(k)) - 1
		}
		sz := uint32(8)
		for sz < uint32(k*4) {
			sz <<= 1
		}
		q.rootTable = make([]rootTableEntry, sz)
		q.rootMask = sz - 1
		for i := range q.rootTable {
			q.rootTable[i].slot = -1
		}
		for slot, key := range q.rootKeys {
			if len(key) < 64 {
				q.rootLenMask |= uint64(1) << uint(len(key))
			} else {
				q.hasLongRootKey = true
			}
			h := quickKeyHashString(key)
			idx := h & q.rootMask
			for q.rootTable[idx].slot >= 0 {
				idx = (idx + 1) & q.rootMask
			}
			q.rootTable[idx] = rootTableEntry{hash: h, slot: int16(slot), key: key}
		}
	}

	if len(q.stages) > 0 && q.stages[0].kind == stageSelect && len(q.rootKeys) > 0 {
		if mask, ok := collectPureRootSlotMask(q.stages[0].expr); ok && mask != 0 {
			q.filterSlot = mask
			q.hasLeadSel = true
		}
	}
	q.csvNeedsRoot = q.computeCSVNeedsRoot()
}

func validateStages(stages []stage) error {
	for i := range stages {
		st := &stages[i]
		if err := validateExpr(st.expr); err != nil {
			return err
		}
		if err := validateExpr(st.aggExpr); err != nil {
			return err
		}
		for j := range st.aggSpecs {
			if err := validateExpr(st.aggSpecs[j].arg); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateExpr(n *exprNode) error {
	if n == nil {
		return nil
	}
	switch n.kind {
	case exprPath:
		for _, s := range n.steps {
			if s.isIter {
				return fmt.Errorf("%w: array/object iterator .[] is not supported inside sub-expressions", ErrSyntax)
			}
		}
	case exprCall1:
		if n.fnCode == fnUnknown {
			return fmt.Errorf("%w: unknown or misplaced function %q", ErrSyntax, n.fnName)
		}
	}
	if err := validateExpr(n.left); err != nil {
		return err
	}
	if err := validateExpr(n.right); err != nil {
		return err
	}
	if err := validateExpr(n.arg); err != nil {
		return err
	}
	for i := range n.obj {
		if err := validateExpr(n.obj[i].expr); err != nil {
			return err
		}
	}
	for i := range n.arr {
		if err := validateExpr(n.arr[i]); err != nil {
			return err
		}
	}
	return nil
}

func cloneStages(src []stage) []stage {
	out := make([]stage, len(src))
	for i, st := range src {
		out[i] = st
		out[i].distinctAggArgs = nil
		out[i].expr = cloneExpr(st.expr)
		out[i].aggExpr = cloneExpr(st.aggExpr)
		if len(st.aggSpecs) > 0 {
			out[i].aggSpecs = make([]aggFieldSpec, len(st.aggSpecs))
			for j, sp := range st.aggSpecs {
				out[i].aggSpecs[j] = sp
				out[i].aggSpecs[j].arg = cloneExpr(sp.arg)
			}
		}
	}
	return out
}

func cloneExpr(n *exprNode) *exprNode {
	if n == nil {
		return nil
	}
	cp := *n
	cp.rootSlot = -1
	cp.left = cloneExpr(n.left)
	cp.right = cloneExpr(n.right)
	cp.arg = cloneExpr(n.arg)
	if len(n.steps) > 0 {
		cp.steps = slices.Clone(n.steps)
	}
	if len(n.obj) > 0 {
		cp.obj = make([]objFieldExpr, len(n.obj))
		for i, f := range n.obj {
			cp.obj[i] = objFieldExpr{key: f.key, prefix: f.prefix, expr: cloneExpr(f.expr)}
		}
	}
	if len(n.arr) > 0 {
		cp.arr = make([]*exprNode, len(n.arr))
		for i, el := range n.arr {
			cp.arr[i] = cloneExpr(el)
		}
	}
	return &cp
}

func quickKeyHashBytes(b []byte) uint32 {
	n := len(b)
	if n == 0 {
		return 0
	}
	return (uint32(n) << 16) ^ (uint32(b[0]) << 8) ^ uint32(b[n-1]) ^ (uint32(b[n>>1]) << 4)
}

func quickKeyHashString(s string) uint32 {
	n := len(s)
	if n == 0 {
		return 0
	}
	return (uint32(n) << 16) ^ (uint32(s[0]) << 8) ^ uint32(s[n-1]) ^ (uint32(s[n>>1]) << 4)
}

func (q *Query) lookupRootSlot(rawInner []byte, hasEsc bool) int {
	if hasEsc {
		return q.lookupRootSlotEscaped(rawInner)
	}
	n := len(rawInner)
	if n < 64 {
		if (q.rootLenMask & (uint64(1) << uint(n))) == 0 {
			return -1
		}
	} else if !q.hasLongRootKey {
		return -1
	}
	var h uint32
	if n > 0 {
		h = (uint32(n) << 16) ^ (uint32(rawInner[0]) << 8) ^ uint32(rawInner[n-1]) ^ (uint32(rawInner[n>>1]) << 4)
	}
	idx := h & q.rootMask
	for {
		ent := q.rootTable[idx]
		if ent.slot < 0 {
			return -1
		}
		if ent.hash == h && len(rawInner) == len(ent.key) && string(rawInner) == ent.key {
			return int(ent.slot)
		}
		idx = (idx + 1) & q.rootMask
	}
}

func (q *Query) lookupRootSlotEscaped(rawInner []byte) int {
	if len(q.rootTable) == 0 {
		return -1
	}
	var stack [128]byte
	b, ok := unescapeJSONString(rawInner, stack[:0])
	if !ok {
		return -1
	}
	n := len(b)
	if n < 64 {
		if (q.rootLenMask & (uint64(1) << uint(n))) == 0 {
			return -1
		}
	} else if !q.hasLongRootKey {
		return -1
	}
	h := quickKeyHashBytes(b)
	idx := h & q.rootMask
	for {
		ent := q.rootTable[idx]
		if ent.slot < 0 {
			return -1
		}
		if ent.hash == h && len(b) == len(ent.key) && string(b) == ent.key {
			return int(ent.slot)
		}
		idx = (idx + 1) & q.rootMask
	}
}

func (q *Query) bindRootSlots(n *exprNode) {
	if n == nil {
		return
	}
	if n.kind == exprPipe {
		q.bindRootSlots(n.left)
		return
	}
	if n.kind == exprPath && len(n.steps) > 0 {
		if n.steps[0].col1 > 0 {
			if n.steps[0].col1-1 > q.maxDollarCol {
				q.maxDollarCol = n.steps[0].col1 - 1
			}
		} else if !n.steps[0].isIndex && !n.steps[0].isIter {
			k := n.steps[0].key
			slot, exists := q.rootKeyIdx[k]
			if !exists {
				if len(q.rootKeys) < 64 {
					slot = len(q.rootKeys)
					q.rootKeyIdx[k] = slot
					q.rootKeys = append(q.rootKeys, k)
					n.rootSlot = slot
				} else {
					n.rootSlot = -1
					q.hasUnboundRootKey = true
				}
			} else {
				n.rootSlot = slot
			}
		}
	}
	q.bindRootSlots(n.left)
	q.bindRootSlots(n.right)
	q.bindRootSlots(n.arg)
	for i := range n.obj {
		q.bindRootSlots(n.obj[i].expr)
	}
	for i := range n.arr {
		q.bindRootSlots(n.arr[i])
	}
}

func collectPureRootSlotMask(n *exprNode) (uint64, bool) {
	if n == nil {
		return 0, true
	}
	switch n.kind {
	case exprLiteral:
		return 0, true
	case exprPath:
		if n.rootSlot < 0 {
			return 0, false
		}
		for _, st := range n.steps {
			if st.isIter {
				return 0, false
			}
		}
		return uint64(1) << uint(n.rootSlot), true
	case exprNeg:
		return collectPureRootSlotMask(n.arg)
	case exprNot:
		if n.arg == nil {
			return 0, false
		}
		return collectPureRootSlotMask(n.arg)
	case exprCall1:
		if n.fnCode == fnHas || n.fnCode == fnKeys ||
			n.fnCode == fnContains || n.fnCode == fnStartsWith || n.fnCode == fnEndsWith ||
			(n.arg == nil && (n.fnCode == fnLength || n.fnCode == fnType || n.fnCode == fnToNumber || n.fnCode == fnToString)) {
			return 0, false
		}
		return collectPureRootSlotMask(n.arg)
	case exprPipe:
		return collectPureRootSlotMask(n.left)
	case exprBinary:
		m1, ok1 := collectPureRootSlotMask(n.left)
		m2, ok2 := collectPureRootSlotMask(n.right)
		return m1 | m2, ok1 && ok2
	default:
		return 0, false
	}
}

// --- Lexer & Recursive-Descent Parser ---

type tokType uint8

const (
	tokEOF tokType = iota
	tokDot
	tokPipe
	tokComma
	tokColon
	tokLParen
	tokRParen
	tokLBrace
	tokRBrace
	tokLBrack
	tokRBrack
	tokIdent
	tokDollarCol
	tokFormat
	tokString
	tokNumber
	tokOp
)

type token struct {
	typ tokType
	val string
}

func lexQuery(s string) ([]token, error) {
	var out []token
	i := 0
	for i < len(s) {
		c := s[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		switch c {
		case '.':
			out = append(out, token{typ: tokDot, val: "."})
			i++
		case '|':
			out = append(out, token{typ: tokPipe, val: "|"})
			i++
		case ',':
			out = append(out, token{typ: tokComma, val: ","})
			i++
		case ':':
			out = append(out, token{typ: tokColon, val: ":"})
			i++
		case '(':
			out = append(out, token{typ: tokLParen, val: "("})
			i++
		case ')':
			out = append(out, token{typ: tokRParen, val: ")"})
			i++
		case '{':
			out = append(out, token{typ: tokLBrace, val: "{"})
			i++
		case '}':
			out = append(out, token{typ: tokRBrace, val: "}"})
			i++
		case '[':
			out = append(out, token{typ: tokLBrack, val: "["})
			i++
		case ']':
			out = append(out, token{typ: tokRBrack, val: "]"})
			i++
		case '"', '\'':
			quote := c
			i++
			var sb strings.Builder
			closed := false
			for i < len(s) {
				if s[i] == '\\' && i+1 < len(s) {
					i++
					switch s[i] {
					case 'b':
						sb.WriteByte('\b')
					case 'f':
						sb.WriteByte('\f')
					case 'n':
						sb.WriteByte('\n')
					case 'r':
						sb.WriteByte('\r')
					case 't':
						sb.WriteByte('\t')
					case 'u':
						if i+4 >= len(s) {
							return nil, fmt.Errorf("%w: invalid \\u escape in query string", ErrSyntax)
						}
						r1, ok := parseHex4([]byte(s[i+1 : i+5]))
						if !ok {
							return nil, fmt.Errorf("%w: invalid \\u escape in query string", ErrSyntax)
						}
						i += 4
						if utf16.IsSurrogate(r1) {
							if i+6 < len(s) && s[i+1] == '\\' && s[i+2] == 'u' {
								if r2, ok2 := parseHex4([]byte(s[i+3 : i+7])); ok2 {
									if comb := utf16.DecodeRune(r1, r2); comb != utf8.RuneError {
										sb.WriteRune(comb)
										i += 6
										i++
										continue
									}
								}
							}
							sb.WriteRune(utf8.RuneError)
						} else {
							sb.WriteRune(r1)
						}
					default:
						sb.WriteByte(s[i])
					}
					i++
					continue
				}
				if s[i] == quote {
					closed = true
					i++
					break
				}
				sb.WriteByte(s[i])
				i++
			}
			if !closed {
				return nil, fmt.Errorf("%w: unterminated string in query", ErrSyntax)
			}
			out = append(out, token{typ: tokString, val: sb.String()})
		case '$':
			start := i + 1
			j := start
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				j++
			}
			if j == start {
				return nil, fmt.Errorf("%w: expected column number after '$'", ErrSyntax)
			}
			out = append(out, token{typ: tokDollarCol, val: s[start:j]})
			i = j
		case '@':
			start := i
			j := i + 1
			for j < len(s) && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z')) {
				j++
			}
			out = append(out, token{typ: tokFormat, val: strings.ToLower(s[start:j])})
			i = j
		default:
			if i+1 < len(s) {
				two := s[i : i+2]
				if two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "//" {
					out = append(out, token{typ: tokOp, val: two})
					i += 2
					continue
				}
			}
			if c == '<' || c == '>' || c == '+' || c == '*' || c == '/' {
				out = append(out, token{typ: tokOp, val: string(c)})
				i++
				continue
			}
			if c == '-' {
				prevIsVal := len(out) > 0 && (out[len(out)-1].typ == tokIdent || out[len(out)-1].typ == tokNumber ||
					out[len(out)-1].typ == tokString || out[len(out)-1].typ == tokRParen || out[len(out)-1].typ == tokRBrack ||
					out[len(out)-1].typ == tokRBrace || out[len(out)-1].typ == tokDot || out[len(out)-1].typ == tokDollarCol)
				if !prevIsVal && i+1 < len(s) && s[i+1] >= '0' && s[i+1] <= '9' {
					j := i + 1
					for j < len(s) && ((s[j] >= '0' && s[j] <= '9') || s[j] == '.' || s[j] == 'e' || s[j] == 'E' || s[j] == '+' || s[j] == '-') {
						if (s[j] == '+' || s[j] == '-') && s[j-1] != 'e' && s[j-1] != 'E' {
							break
						}
						j++
					}
					out = append(out, token{typ: tokNumber, val: s[i:j]})
					i = j
					continue
				}
				out = append(out, token{typ: tokOp, val: "-"})
				i++
				continue
			}
			if c >= '0' && c <= '9' {
				j := i
				for j < len(s) && ((s[j] >= '0' && s[j] <= '9') || s[j] == '.' || s[j] == 'e' || s[j] == 'E' || s[j] == '+' || s[j] == '-') {
					if j > i && (s[j] == '+' || s[j] == '-') && s[j-1] != 'e' && s[j-1] != 'E' {
						break
					}
					j++
				}
				out = append(out, token{typ: tokNumber, val: s[i:j]})
				i = j
				continue
			}
			if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' {
				j := i + 1
				for j < len(s) && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') || (s[j] >= '0' && s[j] <= '9') || s[j] == '_') {
					j++
				}
				ident := s[i:j]
				if (ident == "and" || ident == "or") && !(len(out) > 0 && out[len(out)-1].typ == tokDot) {
					out = append(out, token{typ: tokOp, val: ident})
				} else {
					out = append(out, token{typ: tokIdent, val: ident})
				}
				i = j
				continue
			}
			return nil, fmt.Errorf("%w: unexpected character %q in query", ErrSyntax, c)
		}
	}
	out = append(out, token{typ: tokEOF})
	return out, nil
}

type qParser struct {
	toks []token
	pos  int
}

func (p *qParser) peek() token {
	if p.pos >= len(p.toks) {
		return token{typ: tokEOF}
	}
	return p.toks[p.pos]
}

func (p *qParser) next() token {
	t := p.peek()
	if p.pos < len(p.toks) {
		p.pos++
	}
	return t
}

func (p *qParser) parsePipeline() ([]stage, error) {
	var stages []stage
	for {
		st, extra, err := p.parseStage()
		if err != nil {
			return nil, err
		}
		stages = append(stages, st)
		stages = append(stages, extra...)
		if p.peek().typ != tokPipe {
			break
		}
		p.next()
	}
	return stages, nil
}

func parseAggCallName(name string) (aggOp, float64, bool) {
	switch name {
	case "count":
		return aggCount, 0, true
	case "sum":
		return aggSum, 0, true
	case "avg", "mean":
		return aggAvg, 0, true
	case "min":
		return aggMin, 0, true
	case "max":
		return aggMax, 0, true
	case "p50", "median":
		return aggQuantile, 0.50, true
	case "p90":
		return aggQuantile, 0.90, true
	case "p95":
		return aggQuantile, 0.95, true
	case "p99":
		return aggQuantile, 0.99, true
	default:
		return aggNone, 0, false
	}
}

func resolveBinOp(op string) (binOp, int) {
	switch op {
	case "//":
		return opAlt, 1
	case "or":
		return opOr, 2
	case "and":
		return opAnd, 3
	case "==":
		return opEq, 4
	case "!=":
		return opNe, 4
	case "<":
		return opLt, 4
	case "<=":
		return opLe, 4
	case ">":
		return opGt, 4
	case ">=":
		return opGe, 4
	case "+":
		return opAdd, 5
	case "-":
		return opSub, 5
	case "*":
		return opMul, 6
	case "/":
		return opDiv, 6
	default:
		return opNone, 0
	}
}

func resolveBuiltinFn(name string) builtinFn {
	switch name {
	case "type":
		return fnType
	case "length":
		return fnLength
	case "keys":
		return fnKeys
	case "has":
		return fnHas
	case "contains":
		return fnContains
	case "startswith":
		return fnStartsWith
	case "endswith":
		return fnEndsWith
	case "tonumber":
		return fnToNumber
	case "tostring":
		return fnToString
	default:
		return fnUnknown
	}
}

func (p *qParser) parseStage() (stage, []stage, error) {
	t := p.peek()
	if t.typ == tokFormat {
		p.next()
		switch t.val {
		case "@tsv":
			return stage{kind: stageFormatTSV}, nil, nil
		case "@csv":
			return stage{kind: stageFormatCSV}, nil, nil
		default:
			return stage{}, nil, fmt.Errorf("%w: unsupported formatter %q", ErrSyntax, t.val)
		}
	}

	if t.typ == tokIdent {
		switch t.val {
		case "select":
			p.next()
			if p.next().typ != tokLParen {
				return stage{}, nil, fmt.Errorf("%w: expected '(' after select", ErrSyntax)
			}
			cond, err := p.parsePipeOrExpr()
			if err != nil {
				return stage{}, nil, err
			}
			if p.next().typ != tokRParen {
				return stage{}, nil, fmt.Errorf("%w: expected ')' after select(...)", ErrSyntax)
			}
			return stage{kind: stageSelect, expr: cond}, nil, nil

		case "group_by":
			p.next()
			if p.next().typ != tokLParen {
				return stage{}, nil, fmt.Errorf("%w: expected '(' after group_by", ErrSyntax)
			}
			keyExpr, err := p.parseExpr(0)
			if err != nil {
				return stage{}, nil, err
			}
			if p.next().typ != tokRParen {
				return stage{}, nil, fmt.Errorf("%w: expected ')' after group_by(...)", ErrSyntax)
			}
			defSpecs := []aggFieldSpec{
				{outKey: "key", op: aggGroupKey, arg: keyExpr, argGroup: -1, quantileLeader: -1},
				{outKey: "count", op: aggCount, argGroup: -1, quantileLeader: -1},
			}
			return stage{kind: stageGroupBy, expr: keyExpr, aggSpecs: defSpecs}, nil, nil

		case "sort_by", "rsort_by":
			desc := t.val == "rsort_by"
			p.next()
			if p.next().typ != tokLParen {
				return stage{}, nil, fmt.Errorf("%w: expected '(' after %s", ErrSyntax, t.val)
			}
			ke, err := p.parseExpr(0)
			if err != nil {
				return stage{}, nil, err
			}
			if p.next().typ != tokRParen {
				return stage{}, nil, fmt.Errorf("%w: expected ')' after %s(...)", ErrSyntax, t.val)
			}
			return stage{kind: stageSortBy, expr: ke, sortDesc: desc}, nil, nil

		case "reverse":
			p.next()
			return stage{kind: stageReverse}, nil, nil

		case "limit", "head":
			p.next()
			if p.next().typ != tokLParen {
				return stage{}, nil, fmt.Errorf("%w: expected '(' after %s", ErrSyntax, t.val)
			}
			nt := p.next()
			n, err := strconv.Atoi(nt.val)
			if nt.typ != tokNumber || err != nil || n < 0 {
				return stage{}, nil, fmt.Errorf("%w: invalid limit count %q", ErrSyntax, nt.val)
			}
			if p.next().typ != tokRParen {
				return stage{}, nil, fmt.Errorf("%w: expected ')' after limit(N)", ErrSyntax)
			}
			return stage{kind: stageLimit, limitN: n}, nil, nil
		}

		if op, qVal, isAgg := parseAggCallName(t.val); isAgg {
			p.next()
			var arg *exprNode
			if p.peek().typ == tokLParen {
				p.next()
				if p.peek().typ != tokRParen {
					var err error
					arg, err = p.parseExpr(0)
					if err != nil {
						return stage{}, nil, err
					}
				}
				if p.next().typ != tokRParen {
					return stage{}, nil, fmt.Errorf("%w: expected ')' after %s(...)", ErrSyntax, t.val)
				}
			}
			if arg == nil && op != aggCount {
				arg = &exprNode{kind: exprIdentity, rootSlot: -1}
			}
			return stage{
				kind:      stageAgg,
				aggSingle: op,
				aggExpr:   arg,
				aggSpecs:  []aggFieldSpec{{op: op, arg: arg, quantile: qVal, argGroup: -1, quantileLeader: -1}},
			}, nil, nil
		}
	}

	e, err := p.parseExpr(0)
	if err != nil {
		return stage{}, nil, err
	}
	if e.kind == exprObject {
		if specs, ok := tryExtractGroupAggObject(e, nil); ok {
			return stage{kind: stageAgg, aggSpecs: specs}, nil, nil
		}
	}
	if e.kind == exprPath && pathHasIter(e.steps) {
		stages := splitIterPathStages(e.steps)
		return stages[0], stages[1:], nil
	}
	if e.kind == exprPipe && e.right != nil && e.right.kind == exprPath && pathHasIter(e.right.steps) {
		stages := make([]stage, 0, 4)
		stages = append(stages, stage{kind: stageExpr, expr: e.left})
		stages = append(stages, splitIterPathStages(e.right.steps)...)
		return stages[0], stages[1:], nil
	}
	return stage{kind: stageExpr, expr: e}, nil, nil
}

func pathHasIter(steps []pathStep) bool {
	for _, stp := range steps {
		if stp.isIter {
			return true
		}
	}
	return false
}

func splitIterPathStages(steps []pathStep) []stage {
	var stages []stage
	segStart := 0
	for i, stp := range steps {
		if stp.isIter {
			if i > segStart {
				seg := &exprNode{kind: exprPath, steps: slices.Clone(steps[segStart:i]), rootSlot: -1}
				stages = append(stages, stage{kind: stageExpr, expr: seg})
			}
			stages = append(stages, stage{kind: stageIter})
			segStart = i + 1
		}
	}
	if segStart < len(steps) {
		seg := &exprNode{kind: exprPath, steps: slices.Clone(steps[segStart:]), rootSlot: -1}
		stages = append(stages, stage{kind: stageExpr, expr: seg})
	}
	return stages
}

func tryExtractGroupAggObject(objNode *exprNode, groupKeyExpr *exprNode) ([]aggFieldSpec, bool) {
	if objNode == nil || objNode.kind != exprObject || len(objNode.obj) == 0 {
		return nil, false
	}
	hasRealAgg := false
	specs := make([]aggFieldSpec, 0, len(objNode.obj))
	for _, f := range objNode.obj {
		fe := f.expr
		if fe.kind == exprCall1 {
			if op, qv, ok := parseAggCallName(fe.fnName); ok {
				hasRealAgg = true
				arg := fe.arg
				if arg == nil && op != aggCount {
					arg = &exprNode{kind: exprIdentity, rootSlot: -1}
				}
				specs = append(specs, aggFieldSpec{outKey: f.key, op: op, arg: arg, quantile: qv, argGroup: -1, quantileLeader: -1})
				continue
			}
		}
		if groupKeyExpr != nil && fe.kind == exprPath && len(fe.steps) == 1 && fe.steps[0].key == "key" {
			specs = append(specs, aggFieldSpec{outKey: f.key, op: aggGroupKey, arg: groupKeyExpr, argGroup: -1, quantileLeader: -1})
			continue
		}
		return nil, false
	}
	return specs, hasRealAgg
}

func (p *qParser) parsePipeOrExpr() (*exprNode, error) {
	e, err := p.parseExpr(0)
	if err != nil {
		return nil, err
	}
	for p.peek().typ == tokPipe {
		p.next()
		rhs, err := p.parseExpr(0)
		if err != nil {
			return nil, err
		}
		e = &exprNode{kind: exprPipe, left: e, right: rhs, rootSlot: -1}
	}
	return e, nil
}

func (p *qParser) parseExpr(minPrec int) (*exprNode, error) {
	lhs, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	for {
		t := p.peek()
		if t.typ != tokOp {
			break
		}
		code, prec := resolveBinOp(t.val)
		if prec <= minPrec {
			break
		}
		p.next()
		rhs, err := p.parseExpr(prec)
		if err != nil {
			return nil, err
		}
		lhs = &exprNode{kind: exprBinary, opCode: code, op: t.val, left: lhs, right: rhs, rootSlot: -1}
	}
	return lhs, nil
}

func (p *qParser) parseUnary() (*exprNode, error) {
	if t := p.peek(); t.typ == tokOp && t.val == "-" {
		p.next()
		operand, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		if operand.kind == exprLiteral && operand.lit.kind == KindNumber {
			nf := -operand.lit.num
			if nf == 0 {
				nf = 0
			}
			nd := &exprNode{
				kind:     exprLiteral,
				lit:      FloatValue(nf),
				rootSlot: -1,
			}
			if operand.hasLitInt && operand.litInt != math.MinInt64 {
				nd.litInt = -operand.litInt
				nd.hasLitInt = true
			}
			return nd, nil
		}
		return &exprNode{kind: exprNeg, arg: operand, rootSlot: -1}, nil
	}
	return p.parsePostfix()
}

func (p *qParser) parsePostfix() (*exprNode, error) {
	expr, err := p.parsePrimary()
	if err != nil {
		return nil, err
	}
	for {
		if p.peek().typ == tokDot {
			rhs, err := p.parsePath()
			if err != nil {
				return nil, err
			}
			if rhs.kind == exprIdentity {
				return nil, fmt.Errorf("%w: expected field name after '.'", ErrSyntax)
			}
			expr = &exprNode{kind: exprPipe, left: expr, right: rhs, rootSlot: -1}
			continue
		}
		if p.peek().typ == tokLBrack {
			steps, err := p.parsePathSteps(false)
			if err != nil {
				return nil, err
			}
			rhs := &exprNode{kind: exprPath, steps: steps, rootSlot: -1}
			expr = &exprNode{kind: exprPipe, left: expr, right: rhs, rootSlot: -1}
			continue
		}
		break
	}
	return expr, nil
}

func (p *qParser) parsePrimary() (*exprNode, error) {
	t := p.peek()
	switch t.typ {
	case tokDot:
		return p.parsePath()

	case tokDollarCol:
		p.next()
		col, err := strconv.Atoi(t.val)
		if err != nil || col <= 0 {
			return nil, fmt.Errorf("%w: invalid column $%s", ErrSyntax, t.val)
		}
		return &exprNode{
			kind:     exprPath,
			rootSlot: -1,
			steps:    []pathStep{{col1: col}},
		}, nil

	case tokNumber:
		p.next()
		f, err := strconv.ParseFloat(t.val, 64)
		if err != nil {
			if errors.Is(err, strconv.ErrRange) {
				if math.IsInf(f, 1) {
					f = math.MaxFloat64
				} else if math.IsInf(f, -1) {
					f = -math.MaxFloat64
				}
			} else {
				return nil, fmt.Errorf("%w: invalid number %q", ErrSyntax, t.val)
			}
		}
		if f == 0 {
			f = 0
		}
		rawB := []byte(t.val)
		if f == 0 && len(rawB) > 1 && rawB[0] == '-' {
			rawB = rawB[1:]
		}
		nd := &exprNode{
			kind:     exprLiteral,
			lit:      Value{kind: KindNumber, raw: rawB, num: f, hasNum: true},
			rootSlot: -1,
		}
		if iv, okI := parsePureInt64(rawB); okI {
			nd.litInt = iv
			nd.hasLitInt = true
		}
		return nd, nil

	case tokString:
		p.next()
		return &exprNode{kind: exprLiteral, lit: SyntheticStringValue([]byte(t.val)), rootSlot: -1}, nil

	case tokLParen:
		p.next()
		e, err := p.parsePipeOrExpr()
		if err != nil {
			return nil, err
		}
		if p.next().typ != tokRParen {
			return nil, fmt.Errorf("%w: expected ')'", ErrSyntax)
		}
		return e, nil

	case tokLBrace:
		return p.parseObjectExpr()

	case tokLBrack:
		return p.parseArrayExpr()

	case tokIdent:
		p.next()
		switch t.val {
		case "true":
			return &exprNode{kind: exprLiteral, lit: BoolValue(true), rootSlot: -1}, nil
		case "false":
			return &exprNode{kind: exprLiteral, lit: BoolValue(false), rootSlot: -1}, nil
		case "null":
			return &exprNode{kind: exprLiteral, lit: NullValue(), rootSlot: -1}, nil
		case "not":
			if p.peek().typ == tokLParen {
				p.next()
				arg, err := p.parsePipeOrExpr()
				if err != nil {
					return nil, err
				}
				if p.next().typ != tokRParen {
					return nil, fmt.Errorf("%w: expected ')' after not(...)", ErrSyntax)
				}
				return &exprNode{kind: exprNot, arg: arg, rootSlot: -1}, nil
			}
			nextTyp := p.peek().typ
			if nextTyp == tokEOF || nextTyp == tokPipe || nextTyp == tokRParen || nextTyp == tokRBrack || nextTyp == tokRBrace || nextTyp == tokComma || nextTyp == tokOp {
				return &exprNode{kind: exprNot, arg: nil, rootSlot: -1}, nil
			}
			arg, err := p.parsePostfix()
			if err != nil {
				return nil, err
			}
			return &exprNode{kind: exprNot, arg: arg, rootSlot: -1}, nil
		default:
			var arg *exprNode
			if p.peek().typ == tokLParen {
				p.next()
				if p.peek().typ != tokRParen {
					var err error
					arg, err = p.parseExpr(0)
					if err != nil {
						return nil, err
					}
				}
				if p.next().typ != tokRParen {
					return nil, fmt.Errorf("%w: expected ')' after %s(...)", ErrSyntax, t.val)
				}
			}
			return &exprNode{kind: exprCall1, fnCode: resolveBuiltinFn(t.val), fnName: t.val, arg: arg, rootSlot: -1}, nil
		}

	default:
		return nil, fmt.Errorf("%w: unexpected token %q", ErrSyntax, t.val)
	}
}

func (p *qParser) parsePath() (*exprNode, error) {
	p.next()
	steps, err := p.parsePathSteps(true)
	if err != nil {
		return nil, err
	}
	if len(steps) == 0 {
		return &exprNode{kind: exprIdentity, rootSlot: -1}, nil
	}
	return &exprNode{kind: exprPath, steps: steps, rootSlot: -1}, nil
}

func (p *qParser) parsePathSteps(allowLeadingField bool) ([]pathStep, error) {
	var steps []pathStep
	first := true
	for {
		t := p.peek()
		if (allowLeadingField || !first) && (t.typ == tokIdent || t.typ == tokString || (t.typ == tokOp && (t.val == "and" || t.val == "or"))) {
			p.next()
			steps = append(steps, pathStep{key: t.val})
		} else if t.typ == tokLBrack {
			p.next()
			if p.peek().typ == tokRBrack {
				p.next()
				steps = append(steps, pathStep{isIter: true})
			} else if p.peek().typ == tokString {
				st := p.next()
				if p.next().typ != tokRBrack {
					return nil, fmt.Errorf("%w: expected ']'", ErrSyntax)
				}
				steps = append(steps, pathStep{key: st.val})
			} else if p.peek().typ == tokNumber || (p.peek().typ == tokOp && p.peek().val == "-") {
				sign := 1
				if p.peek().typ == tokOp {
					p.next()
					sign = -1
				}
				nt := p.next()
				idx, err := strconv.Atoi(nt.val)
				if nt.typ != tokNumber || err != nil {
					return nil, fmt.Errorf("%w: invalid array index %q", ErrSyntax, nt.val)
				}
				if p.next().typ != tokRBrack {
					return nil, fmt.Errorf("%w: expected ']'", ErrSyntax)
				}
				steps = append(steps, pathStep{idx: sign * idx, isIndex: true})
			} else {
				return nil, fmt.Errorf("%w: invalid bracket accessor %q", ErrSyntax, p.peek().val)
			}
		} else {
			break
		}
		first = false

		if p.peek().typ == tokDot {
			p.next()
			nt := p.peek()
			if nt.typ != tokIdent && nt.typ != tokString && nt.typ != tokLBrack && !(nt.typ == tokOp && (nt.val == "and" || nt.val == "or")) {
				return nil, fmt.Errorf("%w: expected field name after '.'", ErrSyntax)
			}
			continue
		}
		if p.peek().typ == tokLBrack {
			continue
		}
		break
	}
	return steps, nil
}

func (p *qParser) parseObjectExpr() (*exprNode, error) {
	p.next()
	var fields []objFieldExpr
	if p.peek().typ == tokRBrace {
		p.next()
		return &exprNode{kind: exprObject, obj: fields, rootSlot: -1}, nil
	}
	for {
		kt := p.peek()
		if kt.typ == tokDot {
			pe, err := p.parsePath()
			if err != nil {
				return nil, err
			}
			if pe.kind != exprPath || len(pe.steps) == 0 || pe.steps[len(pe.steps)-1].key == "" {
				return nil, fmt.Errorf("%w: invalid object shorthand field", ErrSyntax)
			}
			k := pe.steps[len(pe.steps)-1].key
			fields = append(fields, objFieldExpr{key: k, expr: pe})
		} else if kt.typ == tokIdent || kt.typ == tokString {
			p.next()
			var valExpr *exprNode
			if p.peek().typ == tokColon {
				p.next()
				var err error
				valExpr, err = p.parseExpr(0)
				if err != nil {
					return nil, err
				}
			} else {
				valExpr = &exprNode{kind: exprPath, steps: []pathStep{{key: kt.val}}, rootSlot: -1}
			}
			fields = append(fields, objFieldExpr{key: kt.val, expr: valExpr})
		} else {
			return nil, fmt.Errorf("%w: expected object key, got %q", ErrSyntax, kt.val)
		}
		if p.peek().typ == tokRBrace {
			p.next()
			break
		}
		if p.next().typ != tokComma {
			return nil, fmt.Errorf("%w: expected ',' or '}' in object constructor", ErrSyntax)
		}
		if p.peek().typ == tokRBrace {
			p.next()
			break
		}
	}
	bakeObjectPrefixes(fields)
	return &exprNode{kind: exprObject, obj: fields, rootSlot: -1}, nil
}

func (p *qParser) parseArrayExpr() (*exprNode, error) {
	p.next()
	var elems []*exprNode
	if p.peek().typ == tokRBrack {
		p.next()
		return &exprNode{kind: exprArray, arr: elems, rootSlot: -1}, nil
	}
	for {
		e, err := p.parseExpr(0)
		if err != nil {
			return nil, err
		}
		elems = append(elems, e)
		if p.peek().typ == tokRBrack {
			p.next()
			break
		}
		if p.next().typ != tokComma {
			return nil, fmt.Errorf("%w: expected ',' or ']' in array constructor", ErrSyntax)
		}
	}
	return &exprNode{kind: exprArray, arr: elems, rootSlot: -1}, nil
}

// --- Expression Evaluation ---

type evalCtx struct {
	rootSlots    [64]Value
	rowCols      [64]Value
	rootSeenMask uint64
	hasRootSlots bool
	csvCols      []Value
	csvSlotCols  *[64]int32
	csvHeaderIdx map[string]int
	scratch      []byte
}

func (ec *evalCtx) allocScratch(b []byte) []byte {
	off := len(ec.scratch)
	ec.scratch = append(ec.scratch, b...)
	return ec.scratch[off:len(ec.scratch)]
}

func appendObjectExprJSON(dst []byte, fields []objFieldExpr, cur Value, ec *evalCtx) []byte {
	if len(fields) == 0 {
		return append(dst, '{', '}')
	}
	for i := range fields {
		dst = append(dst, fields[i].prefix...)
		fv := evalNode(fields[i].expr, cur, ec)
		dst = fv.AppendJSON(dst)
	}
	return append(dst, '}')
}

func appendArrayExprJSON(dst []byte, elems []*exprNode, cur Value, ec *evalCtx) []byte {
	dst = append(dst, '[')
	for i, el := range elems {
		if i > 0 {
			dst = append(dst, ',')
		}
		ev := evalNode(el, cur, ec)
		dst = ev.AppendJSON(dst)
	}
	return append(dst, ']')
}

// evalBool evaluates a predicate directly to a Go bool without materializing intermediate BoolValues.
func evalBool(n *exprNode, cur Value, ec *evalCtx) bool {
	if n == nil {
		return cur.Truthy()
	}
	switch n.kind {
	case exprNot:
		if n.arg == nil {
			return !cur.Truthy()
		}
		return !evalBool(n.arg, cur, ec)

	case exprPipe:
		mid := evalNode(n.left, cur, ec)
		savedSlots := ec.hasRootSlots
		savedCols := ec.csvCols
		savedSlotCols := ec.csvSlotCols
		savedHdr := ec.csvHeaderIdx
		ec.hasRootSlots = false
		ec.csvCols = nil
		ec.csvSlotCols = nil
		ec.csvHeaderIdx = nil
		res := evalBool(n.right, mid, ec)
		ec.hasRootSlots = savedSlots
		ec.csvCols = savedCols
		ec.csvSlotCols = savedSlotCols
		ec.csvHeaderIdx = savedHdr
		return res

	case exprBinary:
		switch n.opCode {
		case opAnd:
			return evalBool(n.left, cur, ec) && evalBool(n.right, cur, ec)
		case opOr:
			return evalBool(n.left, cur, ec) || evalBool(n.right, cur, ec)
		case opEq:
			if n.right.kind == exprLiteral && n.right.lit.kind == KindString {
				lv := evalNode(n.left, cur, ec)
				if lv.kind != KindString {
					return false
				}
				if !lv.hasEsc {
					return bytes.Equal(lv.raw, n.right.lit.raw)
				}
				return valuesEqual(lv, n.right.lit)
			}
			if n.right.hasLitInt {
				return equalsLitInt(evalNode(n.left, cur, ec), n.right)
			}
			return valuesEqual(evalNode(n.left, cur, ec), evalNode(n.right, cur, ec))
		case opNe:
			if n.right.kind == exprLiteral && n.right.lit.kind == KindString {
				lv := evalNode(n.left, cur, ec)
				if lv.kind != KindString {
					return true
				}
				if !lv.hasEsc {
					return !bytes.Equal(lv.raw, n.right.lit.raw)
				}
				return !valuesEqual(lv, n.right.lit)
			}
			if n.right.hasLitInt {
				return !equalsLitInt(evalNode(n.left, cur, ec), n.right)
			}
			return !valuesEqual(evalNode(n.left, cur, ec), evalNode(n.right, cur, ec))
		case opLt:
			if n.right.hasLitInt {
				return compareValueToLitInt(evalNode(n.left, cur, ec), n.right) < 0
			}
			return compareValues(evalNode(n.left, cur, ec), evalNode(n.right, cur, ec)) < 0
		case opLe:
			if n.right.hasLitInt {
				return compareValueToLitInt(evalNode(n.left, cur, ec), n.right) <= 0
			}
			return compareValues(evalNode(n.left, cur, ec), evalNode(n.right, cur, ec)) <= 0
		case opGt:
			if n.right.hasLitInt {
				return compareValueToLitInt(evalNode(n.left, cur, ec), n.right) > 0
			}
			return compareValues(evalNode(n.left, cur, ec), evalNode(n.right, cur, ec)) > 0
		case opGe:
			if n.right.hasLitInt {
				return compareValueToLitInt(evalNode(n.left, cur, ec), n.right) >= 0
			}
			return compareValues(evalNode(n.left, cur, ec), evalNode(n.right, cur, ec)) >= 0
		case opAlt:
			lv := evalNode(n.left, cur, ec)
			if lv.Truthy() {
				return true
			}
			return evalBool(n.right, cur, ec)
		}
	}
	return evalNode(n, cur, ec).Truthy()
}

// compareValueToLitInt compares a against a pre-parsed integer literal node rhs without re-parsing rhs.lit.raw.
func compareValueToLitInt(a Value, rhs *exprNode) int {
	if a.kind == KindNumber {
		if a.hasNum && len(a.raw) < 16 && rhs.litInt >= -9007199254740992 && rhs.litInt <= 9007199254740992 {
			return cmp.Compare(a.num, rhs.lit.num)
		}
		if len(a.raw) > 0 {
			if ia, okA := parsePureInt64(a.raw); okA {
				return cmp.Compare(ia, rhs.litInt)
			}
		}
		if rhs.litInt < -9007199254740992 || rhs.litInt > 9007199254740992 {
			return compareValues(a, rhs.lit)
		}
		if fa, okA := a.Float64(); okA {
			return cmp.Compare(fa, rhs.lit.num)
		}
	}
	return cmp.Compare(a.kind, KindNumber)
}

func equalsLitInt(a Value, rhs *exprNode) bool {
	if a.kind == KindNumber {
		if a.hasNum && len(a.raw) < 16 && rhs.litInt >= -9007199254740992 && rhs.litInt <= 9007199254740992 {
			return a.num == rhs.lit.num
		}
		if len(a.raw) > 0 {
			if ia, okA := parsePureInt64(a.raw); okA {
				return ia == rhs.litInt
			}
		}
		if rhs.litInt < -9007199254740992 || rhs.litInt > 9007199254740992 {
			return valuesEqual(a, rhs.lit)
		}
		if fa, okA := a.Float64(); okA {
			return fa == rhs.lit.num
		}
	}
	return false
}

func evalNode(n *exprNode, cur Value, ec *evalCtx) Value {
	if n == nil {
		return cur
	}
	switch n.kind {
	case exprIdentity:
		return cur
	case exprLiteral:
		return n.lit
	case exprPipe:
		mid := evalNode(n.left, cur, ec)
		savedSlots := ec.hasRootSlots
		savedCols := ec.csvCols
		savedSlotCols := ec.csvSlotCols
		savedHdr := ec.csvHeaderIdx
		ec.hasRootSlots = false
		ec.csvCols = nil
		ec.csvSlotCols = nil
		ec.csvHeaderIdx = nil
		res := evalNode(n.right, mid, ec)
		ec.hasRootSlots = savedSlots
		ec.csvCols = savedCols
		ec.csvSlotCols = savedSlotCols
		ec.csvHeaderIdx = savedHdr
		return res
	case exprNeg:
		v := evalNode(n.arg, cur, ec)
		if f, ok := v.Float64(); ok {
			nf := -f
			if nf == 0 {
				nf = 0
			}
			return FloatValue(nf)
		}
		return NullValue()
	case exprNot:
		if n.arg == nil {
			return BoolValue(!cur.Truthy())
		}
		return BoolValue(!evalBool(n.arg, cur, ec))

	case exprPath:
		v := cur
		startIdx := 0
		if len(ec.csvCols) > 0 {
			s0 := n.steps[0]
			if s0.col1 > 0 {
				if s0.col1-1 < len(ec.csvCols) {
					v = resolveTabularCell(ec.csvCols[s0.col1-1])
				} else {
					return MissingValue()
				}
				startIdx = 1
			} else if !s0.isIndex {
				if ec.csvSlotCols != nil && n.rootSlot >= 0 {
					cIdx := int(ec.csvSlotCols[n.rootSlot])
					if cIdx >= 0 && cIdx < len(ec.csvCols) {
						v = resolveTabularCell(ec.csvCols[cIdx])
					} else {
						return MissingValue()
					}
					startIdx = 1
				} else if ec.csvHeaderIdx != nil {
					if cIdx, ok := ec.csvHeaderIdx[s0.key]; ok && cIdx < len(ec.csvCols) {
						v = resolveTabularCell(ec.csvCols[cIdx])
					} else {
						return MissingValue()
					}
					startIdx = 1
				}
			}
		} else if ec.hasRootSlots && n.rootSlot >= 0 {
			if (ec.rootSeenMask & (uint64(1) << uint(n.rootSlot))) == 0 {
				return MissingValue()
			}
			v = ec.rootSlots[n.rootSlot]
			startIdx = 1
		}
		for i := startIdx; i < len(n.steps); i++ {
			st := n.steps[i]
			if st.col1 > 0 {
				ord := st.col1 - 1
				if v.kind == KindArray {
					nxt, ok := LookupArrayIndex(v.raw, ord)
					if !ok {
						return MissingValue()
					}
					v = nxt
				} else if v.kind == KindObject {
					nxt, ok := lookupObjectOrdinal(v.raw, ord)
					if !ok {
						return MissingValue()
					}
					v = nxt
				} else {
					return MissingValue()
				}
			} else if st.isIndex {
				if v.kind != KindArray {
					return MissingValue()
				}
				nxt, ok := LookupArrayIndex(v.raw, st.idx)
				if !ok {
					return MissingValue()
				}
				v = nxt
			} else {
				if v.kind != KindObject {
					return MissingValue()
				}
				nxt, ok := LookupObjectKey(v.raw, st.key)
				if !ok {
					return MissingValue()
				}
				v = nxt
			}
		}
		return v

	case exprObject:
		var tmp [256]byte
		buf := appendObjectExprJSON(tmp[:0], n.obj, cur, ec)
		return compactObjectValue(ec.allocScratch(buf))

	case exprArray:
		var tmp [256]byte
		buf := appendArrayExprJSON(tmp[:0], n.arr, cur, ec)
		return compactArrayValue(ec.allocScratch(buf))

	case exprCall1:
		return evalBuiltinCall(n.fnCode, n.arg, cur, ec)

	case exprBinary:
		switch n.opCode {
		case opAnd:
			return BoolValue(evalBool(n.left, cur, ec) && evalBool(n.right, cur, ec))
		case opOr:
			return BoolValue(evalBool(n.left, cur, ec) || evalBool(n.right, cur, ec))
		case opAlt:
			lv := evalNode(n.left, cur, ec)
			if lv.Truthy() {
				return lv
			}
			return evalNode(n.right, cur, ec)
		case opEq, opNe, opLt, opLe, opGt, opGe:
			return BoolValue(evalBool(n, cur, ec))
		}
		lv := evalNode(n.left, cur, ec)
		rv := evalNode(n.right, cur, ec)
		return evalBinaryArith(n.opCode, lv, rv, ec)
	}
	return MissingValue()
}

func evalBuiltinCall(fn builtinFn, arg *exprNode, cur Value, ec *evalCtx) Value {
	switch fn {
	case fnType:
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		return SyntheticStringValue([]byte(t.Kind().TypeName()))

	case fnLength:
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		switch t.kind {
		case KindMissing, KindNull:
			return FloatValue(0)
		case KindString:
			var sBuf [128]byte
			b, _ := t.StringBytes(sBuf[:0])
			cnt := 0
			for range string(b) {
				cnt++
			}
			return FloatValue(float64(cnt))
		case KindArray:
			cnt := 0
			ForEachArrayElem(t.raw, func(_ Value) bool { cnt++; return true })
			return FloatValue(float64(cnt))
		case KindObject:
			var stackM [16]objMember
			var scratchK [256]byte
			members := collectUniqueObjectMembers(t.raw, stackM[:0], scratchK[:0])
			return FloatValue(float64(len(members)))
		case KindNumber:
			if f, ok := t.Float64(); ok {
				return FloatValue(math.Abs(f))
			}
		}
		return NullValue()

	case fnKeys:
		if cur.kind == KindArray {
			cnt := 0
			ForEachArrayElem(cur.raw, func(_ Value) bool { cnt++; return true })
			out := make([]byte, 0, cnt*3+2)
			out = append(out, '[')
			for i := range cnt {
				if i > 0 {
					out = append(out, ',')
				}
				out = strconv.AppendInt(out, int64(i), 10)
			}
			out = append(out, ']')
			return compactArrayValue(ec.allocScratch(out))
		}
		if cur.kind != KindObject {
			return NullValue()
		}
		var keys []string
		var sBuf [128]byte
		ForEachObjectMember(cur.raw, func(k []byte, esc bool, _ Value) bool {
			if !esc {
				keys = append(keys, string(k))
			} else if u, ok := unescapeJSONString(k, sBuf[:0]); ok {
				keys = append(keys, string(u))
			}
			return true
		})
		slices.Sort(keys)
		keys = slices.Compact(keys)
		var out []byte
		out = append(out, '[')
		for i, k := range keys {
			if i > 0 {
				out = append(out, ',')
			}
			out = appendQuotedJSONString(out, []byte(k))
		}
		out = append(out, ']')
		return compactArrayValue(ec.allocScratch(out))

	case fnHas:
		if arg == nil {
			return BoolValue(false)
		}
		kv := evalNode(arg, cur, ec)
		if cur.kind == KindObject {
			if ks, ok := kv.String(); ok {
				_, exists := LookupObjectKey(cur.raw, ks)
				return BoolValue(exists)
			}
		} else if cur.kind == KindArray {
			if idx, ok := kv.Int64(); ok && idx >= 0 && idx <= int64(len(cur.raw)) {
				_, exists := LookupArrayIndex(cur.raw, int(idx))
				return BoolValue(exists)
			}
		}
		return BoolValue(false)

	case fnContains, fnStartsWith, fnEndsWith:
		if arg == nil {
			return BoolValue(false)
		}
		av := evalNode(arg, cur, ec)
		if cur.kind == KindString && av.kind == KindString {
			s1 := cur.raw
			var b1 [128]byte
			if cur.hasEsc {
				s1, _ = cur.StringBytes(b1[:0])
			}
			s2 := av.raw
			var b2 [128]byte
			if av.hasEsc {
				s2, _ = av.StringBytes(b2[:0])
			}
			switch fn {
			case fnContains:
				return BoolValue(bytes.Contains(s1, s2))
			case fnStartsWith:
				return BoolValue(bytes.HasPrefix(s1, s2))
			default:
				return BoolValue(bytes.HasSuffix(s1, s2))
			}
		}
		if fn == fnContains {
			return BoolValue(valueContains(cur, av))
		}
		return BoolValue(false)

	case fnToNumber:
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		if f, ok := t.Float64(); ok {
			return FloatValue(f)
		}
		if t.kind == KindString {
			s := t.raw
			var b1 [64]byte
			if t.hasEsc {
				s, _ = t.StringBytes(b1[:0])
			}
			if f, ok := parseFastFloat(s); ok {
				return FloatValue(f)
			}
		}
		return NullValue()

	case fnToString:
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		if t.kind == KindString {
			return t
		}
		var tmp [64]byte
		raw := t.AppendJSON(tmp[:0])
		return SyntheticStringValue(ec.allocScratch(raw))
	}
	return NullValue()
}

func compareValues(a, b Value) int {
	if a.kind == KindNumber && b.kind == KindNumber {
		if a.hasNum && b.hasNum && len(a.raw) < 16 && len(b.raw) < 16 {
			return cmp.Compare(a.num, b.num)
		}
		if len(a.raw) > 0 && len(b.raw) > 0 {
			if ia, okA := parsePureInt64(a.raw); okA {
				if ib, okB := parsePureInt64(b.raw); okB {
					return cmp.Compare(ia, ib)
				}
			}
		}
		fa, okA := a.Float64()
		fb, okB := b.Float64()
		if okA && okB {
			return cmp.Compare(fa, fb)
		}
	}
	if a.kind != b.kind {
		if a.IsNull() && b.IsNull() {
			return 0
		}
		return cmp.Compare(a.kind, b.kind)
	}
	switch a.kind {
	case KindMissing, KindNull:
		return 0
	case KindBool:
		if a.boolVal == b.boolVal {
			return 0
		}
		if !a.boolVal {
			return -1
		}
		return 1
	case KindString:
		if !a.hasEsc && !b.hasEsc {
			return bytes.Compare(a.raw, b.raw)
		}
		var s1, s2 [128]byte
		b1, _ := a.StringBytes(s1[:0])
		b2, _ := b.StringBytes(s2[:0])
		return bytes.Compare(b1, b2)
	case KindArray:
		return compareArrays(a.raw, b.raw)
	case KindObject:
		return compareObjects(a.raw, b.raw)
	default:
		return bytes.Compare(a.AppendJSON(nil), b.AppendJSON(nil))
	}
}

type objMember struct {
	key []byte
	val Value
}

// collectUniqueObjectMembers extracts top-level (unescapedKey, Value) pairs from objBytes with
// jq's last-duplicate-key-wins semantics (preserving first-seen key order), using caller stack buffers.
func collectUniqueObjectMembers(objBytes []byte, dst []objMember, keyScratch []byte) []objMember {
	hasDupCheck := true
	ForEachObjectMember(objBytes, func(k []byte, esc bool, v Value) bool {
		kb := k
		if esc {
			off := len(keyScratch)
			var uTmp [128]byte
			u, ok := unescapeJSONString(k, uTmp[:0])
			if !ok {
				u = k
			}
			keyScratch = append(keyScratch, u...)
			kb = keyScratch[off:]
		}
		if hasDupCheck {
			for i := range dst {
				if bytes.Equal(dst[i].key, kb) {
					dst[i].val = v
					return true
				}
			}
		}
		dst = append(dst, objMember{key: kb, val: v})
		return true
	})
	return dst
}

func forEachUniqueObjectValue(objBytes []byte, fn func(Value) bool) bool {
	var stackM [16]objMember
	var scratchK [256]byte
	members := collectUniqueObjectMembers(objBytes, stackM[:0], scratchK[:0])
	for i := range members {
		if !fn(members[i].val) {
			return true
		}
	}
	return true
}

func compareArrays(rawA, rawB []byte) int {
	posA := skipWS(rawA, 0)
	posB := skipWS(rawB, 0)
	if posA >= len(rawA) || rawA[posA] != '[' || posB >= len(rawB) || rawB[posB] != '[' {
		return bytes.Compare(rawA, rawB)
	}
	posA = skipWS(rawA, posA+1)
	posB = skipWS(rawB, posB+1)
	endA := posA >= len(rawA) || rawA[posA] == ']'
	endB := posB >= len(rawB) || rawB[posB] == ']'
	for !endA && !endB {
		vA, nxtA, okA := parseAt(rawA, posA)
		vB, nxtB, okB := parseAt(rawB, posB)
		if !okA || !okB {
			return bytes.Compare(rawA, rawB)
		}
		if c := compareValues(vA, vB); c != 0 {
			return c
		}
		posA = skipWS(rawA, nxtA)
		posB = skipWS(rawB, nxtB)
		endA = posA >= len(rawA) || rawA[posA] == ']'
		endB = posB >= len(rawB) || rawB[posB] == ']'
		if !endA && rawA[posA] == ',' {
			posA = skipWS(rawA, posA+1)
		}
		if !endB && rawB[posB] == ',' {
			posB = skipWS(rawB, posB+1)
		}
	}
	if endA && endB {
		return 0
	}
	if endA {
		return -1
	}
	return 1
}

func compareObjects(rawA, rawB []byte) int {
	var stackA, stackB [16]objMember
	var scratchA, scratchB [256]byte
	mA := collectUniqueObjectMembers(rawA, stackA[:0], scratchA[:0])
	mB := collectUniqueObjectMembers(rawB, stackB[:0], scratchB[:0])
	slices.SortFunc(mA, func(x, y objMember) int { return bytes.Compare(x.key, y.key) })
	slices.SortFunc(mB, func(x, y objMember) int { return bytes.Compare(x.key, y.key) })

	minLen := min(len(mA), len(mB))
	for i := range minLen {
		if c := bytes.Compare(mA[i].key, mB[i].key); c != 0 {
			return c
		}
	}
	if len(mA) != len(mB) {
		return cmp.Compare(len(mA), len(mB))
	}
	for i := range mA {
		if c := compareValues(mA[i].val, mB[i].val); c != 0 {
			return c
		}
	}
	return 0
}

func valueContains(a, b Value) bool {
	if a.IsNull() && b.IsNull() {
		return true
	}
	if a.kind == KindNumber && b.kind == KindNumber {
		return valuesEqual(a, b)
	}
	if a.kind != b.kind {
		return false
	}
	switch a.kind {
	case KindString:
		var b1, b2 [128]byte
		s1, _ := a.StringBytes(b1[:0])
		s2, _ := b.StringBytes(b2[:0])
		return bytes.Contains(s1, s2)
	case KindArray:
		allFound := true
		ForEachArrayElem(b.raw, func(eb Value) bool {
			found := false
			ForEachArrayElem(a.raw, func(ea Value) bool {
				if valueContains(ea, eb) {
					found = true
					return false
				}
				return true
			})
			if !found {
				allFound = false
				return false
			}
			return true
		})
		return allFound
	case KindObject:
		var stackB [16]objMember
		var scratchB [256]byte
		mB := collectUniqueObjectMembers(b.raw, stackB[:0], scratchB[:0])
		for i := range mB {
			va, exists := LookupObjectKey(a.raw, string(mB[i].key))
			if !exists || !valueContains(va, mB[i].val) {
				return false
			}
		}
		return true
	default:
		return valuesEqual(a, b)
	}
}

func valuesEqual(a, b Value) bool {
	if a.IsNull() && b.IsNull() {
		return true
	}
	if a.kind == KindNumber && b.kind == KindNumber {
		if a.hasNum && b.hasNum && len(a.raw) < 16 && len(b.raw) < 16 {
			return a.num == b.num
		}
		if len(a.raw) > 0 && len(b.raw) > 0 {
			if ia, okA := parsePureInt64(a.raw); okA {
				if ib, okB := parsePureInt64(b.raw); okB {
					return ia == ib
				}
			}
		}
		fa, okA := a.Float64()
		fb, okB := b.Float64()
		if okA && okB {
			return fa == fb
		}
	}
	if a.kind != b.kind {
		return false
	}
	if a.kind == KindString && !a.hasEsc && !b.hasEsc {
		return bytes.Equal(a.raw, b.raw)
	}
	return compareValues(a, b) == 0
}

func clampArithFloat(f float64) Value {
	if math.IsInf(f, 0) {
		if f < 0 {
			return FloatValue(-math.MaxFloat64)
		}
		return FloatValue(math.MaxFloat64)
	}
	return FloatValue(f)
}

func evalBinaryArith(op binOp, a, b Value, ec *evalCtx) Value {
	switch op {
	case opAdd:
		if a.IsNull() {
			if b.IsNull() {
				return NullValue()
			}
			return b
		}
		if b.IsNull() {
			return a
		}
		if a.kind == KindString && b.kind == KindString {
			var s1, s2 [128]byte
			b1, _ := a.StringBytes(s1[:0])
			b2, _ := b.StringBytes(s2[:0])
			off := len(ec.scratch)
			ec.scratch = append(ec.scratch, b1...)
			ec.scratch = append(ec.scratch, b2...)
			return SyntheticStringValue(ec.scratch[off:len(ec.scratch)])
		}
		if a.kind == KindArray && b.kind == KindArray {
			var tmp [256]byte
			out := append(tmp[:0], '[')
			first := true
			ForEachArrayElem(a.raw, func(el Value) bool {
				if !first {
					out = append(out, ',')
				}
				first = false
				out = el.AppendJSON(out)
				return true
			})
			ForEachArrayElem(b.raw, func(el Value) bool {
				if !first {
					out = append(out, ',')
				}
				first = false
				out = el.AppendJSON(out)
				return true
			})
			out = append(out, ']')
			return compactArrayValue(ec.allocScratch(out))
		}
		if a.kind == KindObject && b.kind == KindObject {
			var stackM [16]objMember
			var scratchK [256]byte
			members := collectUniqueObjectMembers(a.raw, stackM[:0], scratchK[:0])
			var stackB [16]objMember
			var scratchB [256]byte
			mB := collectUniqueObjectMembers(b.raw, stackB[:0], scratchB[:0])
			for _, mb := range mB {
				updated := false
				for i := range members {
					if bytes.Equal(members[i].key, mb.key) {
						members[i].val = mb.val
						updated = true
						break
					}
				}
				if !updated {
					members = append(members, mb)
				}
			}
			var tmp [256]byte
			out := append(tmp[:0], '{')
			for i, m := range members {
				if i > 0 {
					out = append(out, ',')
				}
				out = appendQuotedJSONString(out, m.key)
				out = append(out, ':')
				out = m.val.AppendJSON(out)
			}
			out = append(out, '}')
			return compactObjectValue(ec.allocScratch(out))
		}
		fa, okA := a.Float64()
		fb, okB := b.Float64()
		if okA && okB {
			return clampArithFloat(fa + fb)
		}
	case opSub, opMul, opDiv:
		fa, okA := a.Float64()
		fb, okB := b.Float64()
		if okA && okB {
			switch op {
			case opSub:
				return clampArithFloat(fa - fb)
			case opMul:
				return clampArithFloat(fa * fb)
			case opDiv:
				if fb == 0 {
					return NullValue()
				}
				return clampArithFloat(fa / fb)
			}
		}
	}
	return NullValue()
}
