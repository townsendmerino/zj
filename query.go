package zj

import (
	"bytes"
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

type rootTableEntry struct {
	hash uint32
	slot int16
	key  string
}

// Query represents a compiled, immutable, goroutine-safe jq-compatible filter, projection,
// and vectorized aggregation pipeline.
type Query struct {
	src          string
	stages       []stage
	elemSubQuery *Query           // pre-compiled immutable sub-pipeline for top-level `[...]` with leading `.[]`
	rootKeys     []string         // deduplicated root object keys referenced across record stages
	rootKeyIdx   map[string]int   // key -> slot index 0..len(rootKeys)-1 (<= 64)
	rootTable    []rootTableEntry // flat open-addressed O(1) root key table (power-of-2 size)
	rootMask     uint32
	wantMask     uint64 // (1<<len(rootKeys))-1 bitmask of all bound root slots
	filterSlot   uint64 // bitmask of root slots required by a leading select(...) stage!
	hasLeadSel   bool   // stages[0] is stageSelect depending only on root slots
	hasAgg       bool   // pipeline includes an aggregation / group_by / sort_by / reverse / limit reducer
	csvNeedsRoot bool   // true if any stage or terminal output inspects whole-row identity `.` on CSV/TSV inputs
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
	kind      stageKind
	expr      *exprNode
	aggSpecs  []aggFieldSpec // for stageAgg or stageGroupBy
	aggSingle aggOp          // when stageAgg emits a scalar (e.g. "count", "sum(.bytes)", "p99(.ms)")
	aggExpr   *exprNode
	sortDesc  bool
	limitN    int
}

type aggOp uint8

const (
	aggNone aggOp = iota
	aggCount
	aggSum
	aggAvg
	aggMin
	aggMax
	aggQuantile // param holds q in (0, 1), e.g. 0.50, 0.95, 0.99
	aggGroupKey // emits group key in group_by(...) | {key: ..., count: ...}
)

type aggFieldSpec struct {
	outKey   string
	op       aggOp
	arg      *exprNode
	quantile float64
}

type exprKind uint8

const (
	exprIdentity exprKind = iota // .
	exprLiteral                  // number, string, bool, null
	exprPath                     // .a.b[0] or CSV $1 / .col
	exprPipe                     // lhs | rhs (inside subexpressions)
	exprBinary                   // == != < <= > >= + - * / // and or
	exprNot                      // not
	exprCall1                    // length, type, keys, has(k), contains(v), startswith(s), endswith(s), tonumber, tostring
	exprObject                   // {k1: e1, k2: e2}
	exprArray                    // [e1, e2, ...]
)

type pathStep struct {
	key     string
	idx     int
	isIndex bool
	isIter  bool // []
	col1    int  // 1-based $1, $2 tabular column index if > 0
}

type objFieldExpr struct {
	key  string
	expr *exprNode
}

type exprNode struct {
	kind     exprKind
	lit      Value
	steps    []pathStep
	rootSlot int // >= 0 when steps[0] is an object key registered in Query.rootKeys (<64)
	op       string
	left     *exprNode
	right    *exprNode
	fnName   string
	arg      *exprNode
	obj      []objFieldExpr
	arr      []*exprNode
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
		src:        s,
		stages:     stages,
		rootKeyIdx: make(map[string]int),
	}
	q.finalizeBindings()
	if err := validateStages(q.stages); err != nil {
		return nil, err
	}
	if len(q.stages) > 0 && q.stages[0].kind == stageIter {
		sub := &Query{
			src:        s,
			stages:     cloneStages(q.stages[1:]),
			rootKeyIdx: make(map[string]int),
		}
		sub.finalizeBindings()
		q.elemSubQuery = sub
	}
	return q, nil
}

func (q *Query) finalizeBindings() {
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
	}

	// Register up to 64 distinct root object keys across pre-aggregation record stages for single-pass extraction!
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
			break // after .[], group_by, or agg, cur is no longer the root record!
		}
		if st.kind == stageExpr {
			q.bindRootSlots(st.expr)
			break // after a projection/transformation stageExpr, cur changes!
		}
		q.bindRootSlots(st.expr)
	}

	// Build flat power-of-2 open-addressed root key table for O(1) 3-instruction lookup!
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
		switch n.fnName {
		case "type", "length", "keys", "has", "contains", "startswith", "endswith", "tonumber", "tostring":
		default:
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
			cp.obj[i] = objFieldExpr{key: f.key, expr: cloneExpr(f.expr)}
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
	if len(q.rootTable) == 0 {
		return -1
	}
	b := rawInner
	var stack [128]byte
	if hasEsc {
		var ok bool
		b, ok = unescapeJSONString(rawInner, stack[:0])
		if !ok {
			return -1
		}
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
		// Inside `(lhs | rhs)`, only `lhs` receives the root record; `rhs` receives `lhs`'s output!
		q.bindRootSlots(n.left)
		return
	}
	if n.kind == exprPath && len(n.steps) > 0 && !n.steps[0].isIndex && !n.steps[0].isIter && n.steps[0].col1 == 0 {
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
			}
		} else {
			n.rootSlot = slot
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
	case exprNot:
		return collectPureRootSlotMask(n.arg)
	case exprCall1:
		if n.fnName == "has" {
			return 0, false // has() inspects root object
		}
		return collectPureRootSlotMask(n.arg)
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
	tokDollarCol // $1, $2
	tokFormat    // @tsv, @csv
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
					case 'n':
						sb.WriteByte('\n')
					case 'r':
						sb.WriteByte('\r')
					case 't':
						sb.WriteByte('\t')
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
			// Multi-char operators: == != <= >= //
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
				// Negative number literal vs binary minus:
				prevIsVal := len(out) > 0 && (out[len(out)-1].typ == tokIdent || out[len(out)-1].typ == tokNumber ||
					out[len(out)-1].typ == tokString || out[len(out)-1].typ == tokRParen || out[len(out)-1].typ == tokRBrack || out[len(out)-1].typ == tokDollarCol)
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
				if ident == "and" || ident == "or" {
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
			// Default group_by summary emits {key, count} unless followed by an explicit agg object stage!
			defSpecs := []aggFieldSpec{
				{outKey: "key", op: aggGroupKey, arg: keyExpr},
				{outKey: "count", op: aggCount},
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
				aggSpecs:  []aggFieldSpec{{op: op, arg: arg, quantile: qVal}},
			}, nil, nil
		}
	}

	e, err := p.parseExpr(0)
	if err != nil {
		return stage{}, nil, err
	}
	// Check if e is an aggregation object constructor like `{n: count, avg_ms: avg(.ms), p99: p99(.ms)}`!
	if e.kind == exprObject {
		if specs, ok := tryExtractGroupAggObject(e, nil); ok {
			return stage{kind: stageAgg, aggSpecs: specs}, nil, nil
		}
	}
	// Split `.items[].price` into path `.items`, stageIter `.[]`, and `.price` when an iterator `[]` sits inside a path!
	if e.kind == exprPath {
		for idx, stp := range e.steps {
			if stp.isIter {
				var stages []stage
				if idx > 0 {
					prefix := &exprNode{kind: exprPath, steps: slices.Clone(e.steps[:idx]), rootSlot: -1}
					stages = append(stages, stage{kind: stageExpr, expr: prefix})
				}
				stages = append(stages, stage{kind: stageIter})
				if idx+1 < len(e.steps) {
					suffix := &exprNode{kind: exprPath, steps: slices.Clone(e.steps[idx+1:]), rootSlot: -1}
					stages = append(stages, stage{kind: stageExpr, expr: suffix})
				}
				return stages[0], stages[1:], nil
			}
		}
	}
	return stage{kind: stageExpr, expr: e}, nil, nil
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
				specs = append(specs, aggFieldSpec{outKey: f.key, op: op, arg: arg, quantile: qv})
				continue
			}
		}
		if groupKeyExpr != nil && fe.kind == exprPath && len(fe.steps) == 1 && fe.steps[0].key == "key" {
			specs = append(specs, aggFieldSpec{outKey: f.key, op: aggGroupKey, arg: groupKeyExpr})
			continue
		}
		return nil, false
	}
	return specs, hasRealAgg
}

func opPrecedence(op string) int {
	switch op {
	case "//":
		return 1
	case "or":
		return 2
	case "and":
		return 3
	case "==", "!=", "<", "<=", ">", ">=":
		return 4
	case "+", "-":
		return 5
	case "*", "/":
		return 6
	default:
		return 0
	}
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
	lhs, err := p.parsePrimary()
	if err != nil {
		return nil, err
	}
	for {
		t := p.peek()
		if t.typ != tokOp {
			break
		}
		prec := opPrecedence(t.val)
		if prec <= minPrec {
			break
		}
		p.next()
		rhs, err := p.parseExpr(prec)
		if err != nil {
			return nil, err
		}
		lhs = &exprNode{kind: exprBinary, op: t.val, left: lhs, right: rhs, rootSlot: -1}
	}
	// Postfix `| not` inside subexpressions or boolean expressions? Handled as `not` prefix/primary or pipeline.
	return lhs, nil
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
			return nil, fmt.Errorf("%w: invalid number %q", ErrSyntax, t.val)
		}
		return &exprNode{kind: exprLiteral, lit: Value{kind: KindNumber, raw: []byte(t.val), num: f, hasNum: true}, rootSlot: -1}, nil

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
			// Standalone postfix `not` (as in `.a | not` or `select(.a | not)`):
			nextTyp := p.peek().typ
			if nextTyp == tokEOF || nextTyp == tokPipe || nextTyp == tokRParen || nextTyp == tokRBrack || nextTyp == tokRBrace || nextTyp == tokComma || nextTyp == tokOp {
				return &exprNode{kind: exprNot, arg: nil, rootSlot: -1}, nil
			}
			arg, err := p.parsePrimary()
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
			return &exprNode{kind: exprCall1, fnName: t.val, arg: arg, rootSlot: -1}, nil
		}

	default:
		return nil, fmt.Errorf("%w: unexpected token %q", ErrSyntax, t.val)
	}
}

func (p *qParser) parsePath() (*exprNode, error) {
	p.next() // consume leading '.'
	var steps []pathStep

	for {
		t := p.peek()
		if t.typ == tokIdent || t.typ == tokString || (t.typ == tokOp && (t.val == "and" || t.val == "or")) {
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
			} else if p.peek().typ == tokNumber {
				nt := p.next()
				idx, err := strconv.Atoi(nt.val)
				if err != nil {
					return nil, fmt.Errorf("%w: invalid array index %q", ErrSyntax, nt.val)
				}
				if p.next().typ != tokRBrack {
					return nil, fmt.Errorf("%w: expected ']'", ErrSyntax)
				}
				steps = append(steps, pathStep{idx: idx, isIndex: true})
			} else {
				return nil, fmt.Errorf("%w: invalid bracket accessor %q", ErrSyntax, p.peek().val)
			}
		} else {
			break
		}

		// Continue chained accessors: `.a.b` or `.a[0]`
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

	if len(steps) == 0 {
		return &exprNode{kind: exprIdentity, rootSlot: -1}, nil
	}
	return &exprNode{kind: exprPath, steps: steps, rootSlot: -1}, nil
}

func (p *qParser) parseObjectExpr() (*exprNode, error) {
	p.next() // '{'
	var fields []objFieldExpr
	if p.peek().typ == tokRBrace {
		p.next()
		return &exprNode{kind: exprObject, obj: fields, rootSlot: -1}, nil
	}
	for {
		kt := p.peek()
		if kt.typ == tokDot {
			// jq shorthand `{.id, .route}` -> `{id: .id, route: .route}`!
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
				// jq shorthand `{id, route}` -> `{id: .id, route: .route}`!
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
	return &exprNode{kind: exprObject, obj: fields, rootSlot: -1}, nil
}

func (p *qParser) parseArrayExpr() (*exprNode, error) {
	p.next() // '['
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
	hasRootSlots bool
	csvCols      []Value
	csvHeaderIdx map[string]int
	scratch      []byte // arena scratch for constructed objects/arrays within a single record
}

func (ec *evalCtx) allocScratch(b []byte) []byte {
	off := len(ec.scratch)
	ec.scratch = append(ec.scratch, b...)
	return ec.scratch[off:len(ec.scratch)]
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
		savedHdr := ec.csvHeaderIdx
		ec.hasRootSlots = false
		ec.csvCols = nil
		ec.csvHeaderIdx = nil
		res := evalNode(n.right, mid, ec)
		ec.hasRootSlots = savedSlots
		ec.csvCols = savedCols
		ec.csvHeaderIdx = savedHdr
		return res
	case exprNot:
		if n.arg == nil {
			return BoolValue(!cur.Truthy())
		}
		return BoolValue(!evalNode(n.arg, cur, ec).Truthy())

	case exprPath:
		v := cur
		startIdx := 0
		if len(ec.csvCols) > 0 {
			s0 := n.steps[0]
			if s0.col1 > 0 {
				if s0.col1-1 < len(ec.csvCols) {
					v = ec.csvCols[s0.col1-1]
				} else {
					return MissingValue()
				}
				startIdx = 1
			} else if !s0.isIndex && ec.csvHeaderIdx != nil {
				if cIdx, ok := ec.csvHeaderIdx[s0.key]; ok && cIdx < len(ec.csvCols) {
					v = ec.csvCols[cIdx]
				} else {
					return MissingValue()
				}
				startIdx = 1
			}
		} else if ec.hasRootSlots && n.rootSlot >= 0 {
			v = ec.rootSlots[n.rootSlot]
			startIdx = 1
		}
		for i := startIdx; i < len(n.steps); i++ {
			st := n.steps[i]
			if st.isIndex {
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
		buf := tmp[:0]
		buf = append(buf, '{')
		for i, f := range n.obj {
			if i > 0 {
				buf = append(buf, ',')
			}
			buf = appendQuotedJSONString(buf, []byte(f.key))
			buf = append(buf, ':')
			fv := evalNode(f.expr, cur, ec)
			buf = fv.AppendJSON(buf)
		}
		buf = append(buf, '}')
		return Value{kind: KindObject, raw: ec.allocScratch(buf)}

	case exprArray:
		var tmp [256]byte
		buf := tmp[:0]
		buf = append(buf, '[')
		for i, el := range n.arr {
			if i > 0 {
				buf = append(buf, ',')
			}
			ev := evalNode(el, cur, ec)
			buf = ev.AppendJSON(buf)
		}
		buf = append(buf, ']')
		return Value{kind: KindArray, raw: ec.allocScratch(buf)}

	case exprCall1:
		return evalBuiltinCall(n.fnName, n.arg, cur, ec)

	case exprBinary:
		switch n.op {
		case "and":
			if !evalNode(n.left, cur, ec).Truthy() {
				return BoolValue(false)
			}
			return BoolValue(evalNode(n.right, cur, ec).Truthy())
		case "or":
			if evalNode(n.left, cur, ec).Truthy() {
				return BoolValue(true)
			}
			return BoolValue(evalNode(n.right, cur, ec).Truthy())
		case "//":
			lv := evalNode(n.left, cur, ec)
			if lv.Truthy() {
				return lv
			}
			return evalNode(n.right, cur, ec)
		}
		lv := evalNode(n.left, cur, ec)
		rv := evalNode(n.right, cur, ec)
		return evalBinaryValues(n.op, lv, rv, ec)
	}
	return MissingValue()
}

func evalBuiltinCall(name string, arg *exprNode, cur Value, ec *evalCtx) Value {
	switch name {
	case "type":
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		return SyntheticStringValue([]byte(t.Kind().TypeName()))

	case "length":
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
			// Count UTF-8 runes like jq!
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
			cnt := 0
			ForEachObjectMember(t.raw, func(_ []byte, _ bool, _ Value) bool { cnt++; return true })
			return FloatValue(float64(cnt))
		case KindNumber:
			if f, ok := t.Float64(); ok {
				return FloatValue(math.Abs(f))
			}
		}
		return NullValue()

	case "keys":
		if cur.kind == KindArray {
			cnt := 0
			ForEachArrayElem(cur.raw, func(_ Value) bool { cnt++; return true })
			var out []byte
			out = append(out, '[')
			for i := range cnt {
				if i > 0 {
					out = append(out, ',')
				}
				out = strconv.AppendInt(out, int64(i), 10)
			}
			out = append(out, ']')
			return Value{kind: KindArray, raw: ec.allocScratch(out)}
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
		var out []byte
		out = append(out, '[')
		for i, k := range keys {
			if i > 0 {
				out = append(out, ',')
			}
			out = appendQuotedJSONString(out, []byte(k))
		}
		out = append(out, ']')
		return Value{kind: KindArray, raw: ec.allocScratch(out)}

	case "has":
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
			if idx, ok := kv.Int64(); ok && idx >= 0 {
				_, exists := LookupArrayIndex(cur.raw, int(idx))
				return BoolValue(exists)
			}
		}
		return BoolValue(false)

	case "contains", "startswith", "endswith":
		if arg == nil || cur.kind != KindString {
			return BoolValue(false)
		}
		av := evalNode(arg, cur, ec)
		if av.kind != KindString {
			return BoolValue(false)
		}
		var b1, b2 [128]byte
		s1, _ := cur.StringBytes(b1[:0])
		s2, _ := av.StringBytes(b2[:0])
		switch name {
		case "contains":
			return BoolValue(bytes.Contains(s1, s2))
		case "startswith":
			return BoolValue(bytes.HasPrefix(s1, s2))
		default:
			return BoolValue(bytes.HasSuffix(s1, s2))
		}

	case "tonumber":
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		if f, ok := t.Float64(); ok {
			return FloatValue(f)
		}
		if t.kind == KindString {
			var b1 [64]byte
			s, _ := t.StringBytes(b1[:0])
			if f, ok := parseFastFloat(s); ok {
				return FloatValue(f)
			}
		}
		return NullValue()

	case "tostring":
		t := cur
		if arg != nil {
			t = evalNode(arg, cur, ec)
		}
		if t.kind == KindString {
			return t
		}
		raw := t.AppendJSON(nil)
		return SyntheticStringValue(ec.allocScratch(raw))
	}
	return NullValue()
}

func compareValues(a, b Value) int {
	// Exact 64-bit integer comparison before float64 so >2^53 integers compare accurately!
	if (a.kind == KindNumber || (a.kind == KindString && a.isCSV)) &&
		(b.kind == KindNumber || (b.kind == KindString && b.isCSV)) {
		if len(a.raw) > 0 && len(b.raw) > 0 && bytes.IndexAny(a.raw, ".eE") < 0 && bytes.IndexAny(b.raw, ".eE") < 0 {
			if ia, okA := parseFastInt(a.raw); okA {
				if ib, okB := parseFastInt(b.raw); okB {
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
		var s1, s2 [128]byte
		b1, _ := a.StringBytes(s1[:0])
		b2, _ := b.StringBytes(s2[:0])
		return bytes.Compare(b1, b2)
	default:
		return bytes.Compare(a.AppendJSON(nil), b.AppendJSON(nil))
	}
}

func valuesEqual(a, b Value) bool {
	if a.IsNull() && b.IsNull() {
		return true
	}
	if (a.kind == KindNumber || (a.kind == KindString && a.isCSV)) &&
		(b.kind == KindNumber || (b.kind == KindString && b.isCSV)) {
		if len(a.raw) > 0 && len(b.raw) > 0 && bytes.IndexAny(a.raw, ".eE") < 0 && bytes.IndexAny(b.raw, ".eE") < 0 {
			if ia, okA := parseFastInt(a.raw); okA {
				if ib, okB := parseFastInt(b.raw); okB {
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

func evalBinaryValues(op string, a, b Value, ec *evalCtx) Value {
	switch op {
	case "==":
		return BoolValue(valuesEqual(a, b))
	case "!=":
		return BoolValue(!valuesEqual(a, b))
	case "<":
		return BoolValue(compareValues(a, b) < 0)
	case "<=":
		return BoolValue(compareValues(a, b) <= 0)
	case ">":
		return BoolValue(compareValues(a, b) > 0)
	case ">=":
		return BoolValue(compareValues(a, b) >= 0)
	case "+":
		if a.IsNull() {
			return b
		}
		if b.IsNull() {
			return a
		}
		if a.kind == KindString && b.kind == KindString {
			var s1, s2 [128]byte
			b1, _ := a.StringBytes(s1[:0])
			b2, _ := b.StringBytes(s2[:0])
			joined := make([]byte, 0, len(b1)+len(b2))
			joined = append(joined, b1...)
			joined = append(joined, b2...)
			return SyntheticStringValue(ec.allocScratch(joined))
		}
		fa, okA := a.Float64()
		fb, okB := b.Float64()
		if okA && okB {
			return FloatValue(fa + fb)
		}
	case "-", "*", "/":
		fa, okA := a.Float64()
		fb, okB := b.Float64()
		if okA && okB {
			switch op {
			case "-":
				return FloatValue(fa - fb)
			case "*":
				return FloatValue(fa * fb)
			case "/":
				if fb == 0 {
					return NullValue()
				}
				return FloatValue(fa / fb)
			}
		}
	}
	return NullValue()
}
