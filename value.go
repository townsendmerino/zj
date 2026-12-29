// Package zj implements a zero-dependency, multi-core SIMD-accelerated streaming JSON, JSONL,
// CSV, and TSV query, filter, projection, and vectorized aggregation engine.
package zj

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"math/bits"
	"strconv"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/townsendmerino/zj/internal/simd"
)

var (
	// ErrSyntax indicates a malformed query expression or invalid JSON/CSV input when strict mode is enabled.
	ErrSyntax = errors.New("zj: syntax error")
	// ErrLimitExceeded indicates an input record or aggregation state exceeded WithMaxMemory.
	ErrLimitExceeded = errors.New("zj: memory limit exceeded")
)

// SIMDEnabled reports whether hardware SIMD (ARM64 NEON or AMD64 AVX2) is active.
func SIMDEnabled() bool {
	return simd.SIMDEnabled()
}

// Kind identifies the JSON/tabular data type of a Value.
type Kind uint8

const (
	KindMissing Kind = iota
	KindNull
	KindBool
	KindNumber
	KindString
	KindArray
	KindObject
)

func (k Kind) TypeName() string {
	switch k {
	case KindNull:
		return "null"
	case KindBool:
		return "boolean"
	case KindNumber:
		return "number"
	case KindString:
		return "string"
	case KindObject:
		return "object"
	case KindArray:
		return "array"
	default:
		return "null"
	}
}

// Value is a zero-allocation view over a raw JSON or tabular field slice.
// For KindString, raw holds the inner bytes (without surrounding quotes) when fromJSON is true,
// or the raw unquoted tabular cell bytes when fromCSV is true.
type Value struct {
	raw     []byte
	num     float64
	kind    Kind
	hasEsc  bool // JSON backslash escape or CSV doubled-quote escape present in raw
	isCSV   bool // CSV doubled-quote "" escaping instead of JSON backslash
	hasNum  bool // num is already parsed (synthetic arithmetic/aggregation result)
	boolVal bool
}

func MissingValue() Value                 { return Value{kind: KindMissing} }
func NullValue() Value                    { return Value{kind: KindNull, raw: []byte("null")} }
func BoolValue(v bool) Value              { return Value{kind: KindBool, boolVal: v} }
func FloatValue(v float64) Value          { return Value{kind: KindNumber, num: v, hasNum: true} }
func SyntheticStringValue(s []byte) Value { return Value{kind: KindString, raw: s} }

func (v Value) Kind() Kind   { return v.kind }
func (v Value) Exists() bool { return v.kind != KindMissing }
func (v Value) IsNull() bool { return v.kind == KindNull || v.kind == KindMissing }
func (v Value) Raw() []byte  { return v.raw }

func (v Value) Truthy() bool {
	switch v.kind {
	case KindMissing, KindNull:
		return false
	case KindBool:
		return v.boolVal
	default:
		return true
	}
}

func (v Value) Bool() (bool, bool) {
	if v.kind == KindBool {
		return v.boolVal, true
	}
	return false, false
}

// Float64 parses or returns the numeric value of v (including numeric CSV cells!).
func (v Value) Float64() (float64, bool) {
	if v.hasNum {
		return v.num, true
	}
	if v.kind != KindNumber && !(v.kind == KindString && v.isCSV) {
		return 0, false
	}
	return parseFastFloat(v.raw)
}

// Int64 parses or returns the signed 64-bit integer value of v.
func (v Value) Int64() (int64, bool) {
	if v.hasNum {
		if v.num >= float64(math.MinInt64) && v.num < float64(math.MaxInt64) {
			return int64(v.num), true
		}
		return 0, false
	}
	if v.kind != KindNumber && !(v.kind == KindString && v.isCSV) {
		return 0, false
	}
	return parseFastInt(v.raw)
}

// StringBytes appends or returns the unescaped UTF-8 bytes of a KindString value without
// allocating when the string contains no escape sequences.
func (v Value) StringBytes(scratch []byte) ([]byte, bool) {
	if v.kind != KindString {
		return nil, false
	}
	if !v.hasEsc {
		return v.raw, true
	}
	if v.isCSV {
		out := scratch[:0]
		for i := 0; i < len(v.raw); i++ {
			c := v.raw[i]
			out = append(out, c)
			if c == '"' && i+1 < len(v.raw) && v.raw[i+1] == '"' {
				i++
			}
		}
		return out, true
	}
	return unescapeJSONString(v.raw, scratch[:0])
}

// String returns the Go string representation for KindString values.
func (v Value) String() (string, bool) {
	var stack [128]byte
	b, ok := v.StringBytes(stack[:0])
	if !ok {
		return "", false
	}
	return string(b), true
}

// AppendJSON appends the compact valid JSON serialization of v to dst.
func (v Value) AppendJSON(dst []byte) []byte {
	switch v.kind {
	case KindMissing, KindNull:
		return append(dst, "null"...)
	case KindBool:
		if v.boolVal {
			return append(dst, "true"...)
		}
		return append(dst, "false"...)
	case KindNumber:
		if len(v.raw) > 0 && !v.hasNum {
			return append(dst, v.raw...)
		}
		if math.IsNaN(v.num) || math.IsInf(v.num, 0) {
			return append(dst, "null"...)
		}
		if iv := int64(v.num); float64(iv) == v.num && v.num >= -9007199254740992 && v.num <= 9007199254740992 {
			return strconv.AppendInt(dst, iv, 10)
		}
		return strconv.AppendFloat(dst, v.num, 'g', -1, 64)
	case KindString:
		if !v.isCSV {
			if !v.hasEsc && isCleanJSONStringInner(v.raw) {
				dst = append(dst, '"')
				dst = append(dst, v.raw...)
				return append(dst, '"')
			}
		}
		var tmp [256]byte
		plain, ok := v.StringBytes(tmp[:0])
		if !ok {
			return appendQuotedJSONString(dst, v.raw)
		}
		return appendQuotedJSONString(dst, plain)
	case KindObject, KindArray:
		return appendCompactJSON(dst, v.raw)
	default:
		return append(dst, "null"...)
	}
}

// AppendRaw appends v in jq "-r" (--raw-output) format: unquoted UTF-8 for strings, compact JSON otherwise.
func (v Value) AppendRaw(dst []byte) []byte {
	if v.kind == KindString {
		if !v.hasEsc {
			return append(dst, v.raw...)
		}
		var tmp [256]byte
		plain, ok := v.StringBytes(tmp[:0])
		if !ok {
			return append(dst, v.raw...)
		}
		return append(dst, plain...)
	}
	return v.AppendJSON(dst)
}

func isCleanJSONStringInner(b []byte) bool {
	for _, c := range b {
		if c < 0x20 || c == '"' || c == '\\' {
			return false
		}
	}
	return true
}

func appendQuotedJSONString(dst, s []byte) []byte {
	dst = append(dst, '"')
	start := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 0x20 && c != '"' && c != '\\' {
			continue
		}
		if i > start {
			dst = append(dst, s[start:i]...)
		}
		switch c {
		case '"':
			dst = append(dst, '\\', '"')
		case '\\':
			dst = append(dst, '\\', '\\')
		case '\b':
			dst = append(dst, '\\', 'b')
		case '\f':
			dst = append(dst, '\\', 'f')
		case '\n':
			dst = append(dst, '\\', 'n')
		case '\r':
			dst = append(dst, '\\', 'r')
		case '\t':
			dst = append(dst, '\\', 't')
		default:
			const hex = "0123456789abcdef"
			dst = append(dst, '\\', 'u', '0', '0', hex[c>>4], hex[c&0x0f])
		}
		start = i + 1
	}
	if start < len(s) {
		dst = append(dst, s[start:]...)
	}
	return append(dst, '"')
}

func appendCompactJSON(dst, raw []byte) []byte {
	inStr := false
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if inStr {
			if c < 0x20 {
				const hex = "0123456789abcdef"
				switch c {
				case '\b':
					dst = append(dst, '\\', 'b')
				case '\f':
					dst = append(dst, '\\', 'f')
				case '\n':
					dst = append(dst, '\\', 'n')
				case '\r':
					dst = append(dst, '\\', 'r')
				case '\t':
					dst = append(dst, '\\', 't')
				default:
					dst = append(dst, '\\', 'u', '0', '0', hex[c>>4], hex[c&0x0f])
				}
				continue
			}
			dst = append(dst, c)
			if c == '\\' && i+1 < len(raw) {
				i++
				dst = append(dst, raw[i])
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		switch c {
		case ' ', '\t', '\r', '\n':
			continue
		case '"':
			inStr = true
			dst = append(dst, c)
		default:
			dst = append(dst, c)
		}
	}
	return dst
}

func parseFastInt(b []byte) (int64, bool) {
	if len(b) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	if b[0] == '-' {
		neg = true
		i = 1
	} else if b[0] == '+' {
		i = 1
	}
	if i >= len(b) || len(b)-i > 19 {
		goto slow
	}
	{
		var acc uint64
		for ; i < len(b); i++ {
			d := b[i] - '0'
			if d > 9 {
				goto slow
			}
			acc = acc*10 + uint64(d)
		}
		if neg {
			if acc > 1<<63 {
				return 0, false
			}
			if acc == 1<<63 {
				return math.MinInt64, true
			}
			return -int64(acc), true
		}
		if acc > math.MaxInt64 {
			return 0, false
		}
		return int64(acc), true
	}
slow:
	v, err := strconv.ParseInt(string(b), 10, 64)
	if err == nil {
		return v, true
	}
	// Only attempt float->int64 conversion for exponential/fractional literals (e.g. 1e5), never out-of-range integers!
	if bytes.IndexAny(b, ".eE") >= 0 {
		f, ferr := parseFastFloat(b)
		if ferr && f > -9223372036854775808.0 && f < 9223372036854775808.0 && float64(int64(f)) == f {
			return int64(f), true
		}
	}
	return 0, false
}

var pow10Table = [...]float64{
	1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
	1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
}

// parseFastFloat parses common integers and fixed-decimal floats in zero allocations,
// falling back to strconv.ParseFloat for scientific notation or >15-digit mantissas.
func parseFastFloat(b []byte) (float64, bool) {
	if len(b) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	if b[0] == '-' {
		neg = true
		i = 1
	} else if b[0] == '+' {
		i = 1
	}
	if i >= len(b) {
		return 0, false
	}
	var mant uint64
	digits := 0
	fracDigits := 0
	seenDot := false
	for ; i < len(b); i++ {
		c := b[i]
		if c >= '0' && c <= '9' {
			digits++
			if digits > 15 {
				goto fallback
			}
			mant = mant*10 + uint64(c-'0')
			if seenDot {
				fracDigits++
			}
			continue
		}
		if c == '.' && !seenDot {
			seenDot = true
			continue
		}
		goto fallback
	}
	if digits == 0 || fracDigits >= len(pow10Table) {
		goto fallback
	}
	{
		res := float64(mant)
		if fracDigits > 0 {
			res /= pow10Table[fracDigits]
		}
		if neg {
			res = -res
		}
		return res, true
	}
fallback:
	f, err := strconv.ParseFloat(string(b), 64)
	return f, err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
}

func parseHex4(b []byte) (rune, bool) {
	if len(b) < 4 {
		return 0, false
	}
	var v rune
	for i := range 4 {
		c := b[i]
		var d rune
		switch {
		case c >= '0' && c <= '9':
			d = rune(c - '0')
		case c >= 'a' && c <= 'f':
			d = rune(c-'a') + 10
		case c >= 'A' && c <= 'F':
			d = rune(c-'A') + 10
		default:
			return 0, false
		}
		v = (v << 4) | d
	}
	return v, true
}

func unescapeJSONString(src, dst []byte) ([]byte, bool) {
	for i := 0; i < len(src); i++ {
		c := src[i]
		if c != '\\' {
			dst = append(dst, c)
			continue
		}
		i++
		if i >= len(src) {
			return nil, false
		}
		switch src[i] {
		case '"', '\\', '/':
			dst = append(dst, src[i])
		case 'b':
			dst = append(dst, '\b')
		case 'f':
			dst = append(dst, '\f')
		case 'n':
			dst = append(dst, '\n')
		case 'r':
			dst = append(dst, '\r')
		case 't':
			dst = append(dst, '\t')
		case 'u':
			if i+4 >= len(src) {
				return nil, false
			}
			r1, ok := parseHex4(src[i+1 : i+5])
			if !ok {
				return nil, false
			}
			i += 4
			if utf16.IsSurrogate(r1) {
				if i+6 < len(src) && src[i+1] == '\\' && src[i+2] == 'u' {
					if r2, ok2 := parseHex4(src[i+3 : i+7]); ok2 {
						comb := utf16.DecodeRune(r1, r2)
						if comb != utf8.RuneError {
							dst = utf8.AppendRune(dst, comb)
							i += 6
							continue
						}
					}
				}
				dst = utf8.AppendRune(dst, utf8.RuneError)
				continue
			}
			dst = utf8.AppendRune(dst, r1)
		default:
			return nil, false
		}
	}
	return dst, true
}

// skipWS advances pos past JSON whitespace (' ', '\t', '\r', '\n').
func skipWS(b []byte, pos int) int {
	for pos < len(b) {
		switch b[pos] {
		case ' ', '\t', '\r', '\n':
			pos++
		default:
			return pos
		}
	}
	return pos
}

// scanString scans a quoted JSON string starting at b[pos] == '"', returning the inner bytes,
// whether any backslash escape occurred, and the index immediately after the closing '"'.
func scanString(b []byte, pos int) (inner []byte, hasEsc bool, next int, ok bool) {
	if pos >= len(b) || b[pos] != '"' {
		return nil, false, pos, false
	}
	start := pos + 1
	i := start
	for i < len(b) {
		// Fast bytes.IndexByte for next '"' using stdlib SIMD assembly!
		rel := bytes.IndexByte(b[i:], '"')
		if rel < 0 {
			return nil, false, len(b), false
		}
		qPos := i + rel
		// Count consecutive preceding backslashes.
		bs := 0
		for k := qPos - 1; k >= start && b[k] == '\\'; k-- {
			bs++
		}
		if bs > 0 {
			hasEsc = true
		}
		if (bs & 1) == 0 {
			// Check if an earlier backslash existed in b[start:qPos] when bs == 0!
			if !hasEsc && bytes.IndexByte(b[i:qPos], '\\') >= 0 {
				hasEsc = true
			}
			return b[start:qPos], hasEsc, qPos + 1, true
		}
		i = qPos + 1
	}
	return nil, false, len(b), false
}

// skipComposite skips a balanced '{...}' or '[...]' starting at b[pos], accelerating large
// nested objects/arrays (>= 128 bytes) with 64-byte SIMD structural bitmasks!
func skipComposite(b []byte, pos int) (int, bool) {
	n := len(b)
	if pos >= n || (b[pos] != '{' && b[pos] != '[') {
		return pos, false
	}
	if n-pos < 128 {
		depth := 1
		i := pos + 1
		for i < n {
			c := b[i]
			if c == '"' {
				_, _, nxt, ok := scanString(b, i)
				if !ok {
					return n, false
				}
				i = nxt
				continue
			}
			if c == '\\' {
				return i, false
			}
			if c == '{' || c == '[' {
				depth++
			} else if c == '}' || c == ']' {
				depth--
				if depth == 0 {
					return i + 1, true
				}
			}
			i++
		}
		return n, false
	}

	// SIMD 64-byte fast subtree skipper!
	depth := 0
	var st simd.ScanState
	i := pos
	for i+64 <= n {
		blk := (*[64]byte)(b[i : i+64])
		masks := simd.ClassifyBlock64(blk, ',')
		inStr, openM, closeM, _, _, _ := simd.ResolveJSONBlock(masks, &st)
		if (masks.Backsl &^ inStr) != 0 {
			return i, false
		}
		both := openM | closeM
		if both == 0 {
			i += 64
			continue
		}
		// Fast whole-block leap whenever depth cannot drop to <= 0 inside this 64-byte block!
		nClose := bits.OnesCount64(closeM)
		if depth > nClose {
			depth += bits.OnesCount64(openM) - nClose
			i += 64
			continue
		}
		for both != 0 {
			bit := bits.TrailingZeros64(both)
			mask := uint64(1) << uint(bit)
			if (openM & mask) != 0 {
				depth++
			} else {
				depth--
				if depth == 0 {
					return i + bit + 1, true
				}
				if depth < 0 {
					return i + bit, false
				}
			}
			both &^= mask
		}
		i += 64
	}
	if i < n {
		masks := simd.ClassifyTail(b[i:], ',')
		inStr, openM, closeM, _, _, _ := simd.ResolveJSONBlock(masks, &st)
		if (masks.Backsl &^ inStr) != 0 {
			return i, false
		}
		both := openM | closeM
		for both != 0 {
			bit := bits.TrailingZeros64(both)
			mask := uint64(1) << uint(bit)
			if (openM & mask) != 0 {
				depth++
			} else {
				depth--
				if depth == 0 {
					return i + bit + 1, true
				}
				if depth < 0 {
					return i + bit, false
				}
			}
			both &^= mask
		}
	}
	return n, false
}

// parseAt parses or views a single JSON value at b[pos], returning the zero-alloc Value and next offset.
func parseAt(b []byte, pos int) (Value, int, bool) {
	pos = skipWS(b, pos)
	if pos >= len(b) {
		return MissingValue(), pos, false
	}
	switch b[pos] {
	case '"':
		inner, hasEsc, nxt, ok := scanString(b, pos)
		if !ok {
			return MissingValue(), nxt, false
		}
		return Value{kind: KindString, raw: inner, hasEsc: hasEsc}, nxt, true

	case '{':
		end, ok := skipComposite(b, pos)
		if !ok || !validCompositeZeroAlloc(b[pos:end]) {
			return MissingValue(), end, false
		}
		return Value{kind: KindObject, raw: b[pos:end]}, end, true

	case '[':
		end, ok := skipComposite(b, pos)
		if !ok || !validCompositeZeroAlloc(b[pos:end]) {
			return MissingValue(), end, false
		}
		return Value{kind: KindArray, raw: b[pos:end]}, end, true

	case 't':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "true" && isJSONTerm(b, pos+4) {
			return BoolValue(true), pos + 4, true
		}
		return MissingValue(), pos, false

	case 'f':
		if pos+5 <= len(b) && string(b[pos:pos+5]) == "false" && isJSONTerm(b, pos+5) {
			return BoolValue(false), pos + 5, true
		}
		return MissingValue(), pos, false

	case 'n':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "null" && isJSONTerm(b, pos+4) {
			return NullValue(), pos + 4, true
		}
		return MissingValue(), pos, false

	default:
		end, ok := scanJSONNumberEnd(b, pos)
		if !ok {
			return MissingValue(), pos, false
		}
		return Value{kind: KindNumber, raw: b[pos:end]}, end, true
	}
}

// scanJSONNumberEnd validates and advances past an RFC-8259 JSON number starting at b[pos].
func scanJSONNumberEnd(b []byte, pos int) (int, bool) {
	n := len(b)
	i := pos
	if i >= n {
		return pos, false
	}
	if b[i] == '-' {
		i++
		if i >= n {
			return pos, false
		}
	}
	if b[i] == '0' {
		i++
	} else if b[i] >= '1' && b[i] <= '9' {
		i++
		for i < n && b[i] >= '0' && b[i] <= '9' {
			i++
		}
	} else {
		return pos, false
	}
	if i < n && b[i] == '.' {
		i++
		if i >= n || b[i] < '0' || b[i] > '9' {
			return pos, false
		}
		for i < n && b[i] >= '0' && b[i] <= '9' {
			i++
		}
	}
	if i < n && (b[i] == 'e' || b[i] == 'E') {
		i++
		if i < n && (b[i] == '+' || b[i] == '-') {
			i++
		}
		if i >= n || b[i] < '0' || b[i] > '9' {
			return pos, false
		}
		for i < n && b[i] >= '0' && b[i] <= '9' {
			i++
		}
	}
	if !isJSONTerm(b, i) {
		return pos, false
	}
	return i, true
}

func isJSONTerm(b []byte, pos int) bool {
	if pos >= len(b) {
		return true
	}
	switch b[pos] {
	case ' ', '\t', '\r', '\n', ',', '}', ']':
		return true
	default:
		return false
	}
}

// skipValueFast advances past a single JSON value at b[pos] without constructing a Value.
func skipValueFast(b []byte, pos int) (int, bool) {
	pos = skipWS(b, pos)
	if pos >= len(b) {
		return pos, false
	}
	switch b[pos] {
	case '"':
		_, _, nxt, ok := scanString(b, pos)
		return nxt, ok
	case '{', '[':
		return skipComposite(b, pos)
	case 't':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "true" && isJSONTerm(b, pos+4) {
			return pos + 4, true
		}
		return pos, false
	case 'n':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "null" && isJSONTerm(b, pos+4) {
			return pos + 4, true
		}
		return pos, false
	case 'f':
		if pos+5 <= len(b) && string(b[pos:pos+5]) == "false" && isJSONTerm(b, pos+5) {
			return pos + 5, true
		}
		return pos, false
	default:
		return scanJSONNumberEnd(b, pos)
	}
}

func keyMatches(rawInner []byte, hasEsc bool, want string) bool {
	if !hasEsc {
		return len(rawInner) == len(want) && string(rawInner) == want
	}
	var stack [128]byte
	u, ok := unescapeJSONString(rawInner, stack[:0])
	return ok && len(u) == len(want) && string(u) == want
}

// LookupObjectKey finds a field key inside a JSON object view in zero allocations
// (matching jq's last-duplicate-key-wins semantics), skipping non-matching subtrees with SIMD bitmasks.
func LookupObjectKey(objBytes []byte, key string) (Value, bool) {
	pos := skipWS(objBytes, 0)
	if pos >= len(objBytes) || objBytes[pos] != '{' {
		return MissingValue(), false
	}
	pos = skipWS(objBytes, pos+1)
	if pos < len(objBytes) && objBytes[pos] == '}' {
		return MissingValue(), false
	}
	var foundVal Value
	found := false
	for pos < len(objBytes) {
		kInner, kEsc, nxt, ok := scanString(objBytes, pos)
		if !ok {
			return MissingValue(), false
		}
		pos = skipWS(objBytes, nxt)
		if pos >= len(objBytes) || objBytes[pos] != ':' {
			return MissingValue(), false
		}
		pos = skipWS(objBytes, pos+1)
		var endV int
		var okV bool
		if keyMatches(kInner, kEsc, key) {
			foundVal, endV, okV = parseAt(objBytes, pos)
			if !okV {
				return MissingValue(), false
			}
			found = true
		} else {
			endV, okV = skipValueFast(objBytes, pos)
			if !okV {
				return MissingValue(), false
			}
		}
		pos = skipWS(objBytes, endV)
		if pos >= len(objBytes) {
			return MissingValue(), false
		}
		if objBytes[pos] == '}' {
			if !found {
				return MissingValue(), false
			}
			return foundVal, true
		}
		if objBytes[pos] != ',' {
			return MissingValue(), false
		}
		pos = skipWS(objBytes, pos+1)
	}
	return MissingValue(), false
}

// LookupArrayIndex extracts element idx (supports negative indices from end) from a JSON array view.
func LookupArrayIndex(arrBytes []byte, idx int) (Value, bool) {
	if idx < 0 {
		var elems []Value
		ok := ForEachArrayElem(arrBytes, func(v Value) bool {
			elems = append(elems, v)
			return true
		})
		if !ok {
			return MissingValue(), false
		}
		realIdx := len(elems) + idx
		if realIdx < 0 || realIdx >= len(elems) {
			return MissingValue(), false
		}
		return elems[realIdx], true
	}
	cur := 0
	var found Value
	var hit bool
	ok := ForEachArrayElem(arrBytes, func(v Value) bool {
		if cur == idx {
			found = v
			hit = true
			return false
		}
		cur++
		return true
	})
	if !ok && !hit {
		return MissingValue(), false
	}
	return found, hit
}

// ForEachArrayElem iterates through all top-level elements of a JSON array view.
func ForEachArrayElem(arrBytes []byte, fn func(Value) bool) bool {
	pos := skipWS(arrBytes, 0)
	if pos >= len(arrBytes) || arrBytes[pos] != '[' {
		return false
	}
	pos = skipWS(arrBytes, pos+1)
	if pos < len(arrBytes) && arrBytes[pos] == ']' {
		return true
	}
	for pos < len(arrBytes) {
		v, endV, ok := parseAt(arrBytes, pos)
		if !ok {
			return false
		}
		if !fn(v) {
			return true
		}
		pos = skipWS(arrBytes, endV)
		if pos >= len(arrBytes) {
			return false
		}
		if arrBytes[pos] == ']' {
			return true
		}
		if arrBytes[pos] != ',' {
			return false
		}
		pos = skipWS(arrBytes, pos+1)
	}
	return false
}

// ForEachObjectMember iterates through all top-level key/value pairs of a JSON object view.
func ForEachObjectMember(objBytes []byte, fn func(key []byte, keyHasEsc bool, val Value) bool) bool {
	pos := skipWS(objBytes, 0)
	if pos >= len(objBytes) || objBytes[pos] != '{' {
		return false
	}
	pos = skipWS(objBytes, pos+1)
	if pos < len(objBytes) && objBytes[pos] == '}' {
		return true
	}
	for pos < len(objBytes) {
		kInner, kEsc, nxt, ok := scanString(objBytes, pos)
		if !ok {
			return false
		}
		pos = skipWS(objBytes, nxt)
		if pos >= len(objBytes) || objBytes[pos] != ':' {
			return false
		}
		v, endV, okV := parseAt(objBytes, pos+1)
		if !okV {
			return false
		}
		if !fn(kInner, kEsc, v) {
			return true
		}
		pos = skipWS(objBytes, endV)
		if pos >= len(objBytes) {
			return false
		}
		if objBytes[pos] == '}' {
			return true
		}
		if objBytes[pos] != ',' {
			return false
		}
		pos = skipWS(objBytes, pos+1)
	}
	return false
}

// Get extracts a nested JSON value along path steps (string keys or integer indices encoded as decimal strings when starting on '[')
// in zero heap allocations, skipping non-matching subtrees with SIMD structural bitmasks.
func Get(jsonBytes []byte, path ...string) (Value, bool) {
	cur, _, ok := parseAt(jsonBytes, 0)
	if !ok {
		return MissingValue(), false
	}
	for _, step := range path {
		switch cur.kind {
		case KindObject:
			nxt, okK := LookupObjectKey(cur.raw, step)
			if !okK {
				return MissingValue(), false
			}
			cur = nxt
		case KindArray:
			idx, err := strconv.Atoi(step)
			if err != nil {
				return MissingValue(), false
			}
			nxt, okI := LookupArrayIndex(cur.raw, idx)
			if !okI {
				return MissingValue(), false
			}
			cur = nxt
		default:
			return MissingValue(), false
		}
	}
	return cur, true
}

// GetString is a zero-copy convenience wrapper around Get returning a Go string.
func GetString(jsonBytes []byte, path ...string) (string, bool) {
	v, ok := Get(jsonBytes, path...)
	if !ok {
		return "", false
	}
	return v.String()
}

// GetInt is a zero-allocation convenience wrapper around Get returning an int64.
func GetInt(jsonBytes []byte, path ...string) (int64, bool) {
	v, ok := Get(jsonBytes, path...)
	if !ok {
		return 0, false
	}
	return v.Int64()
}

// GetFloat is a zero-allocation convenience wrapper around Get returning a float64.
func GetFloat(jsonBytes []byte, path ...string) (float64, bool) {
	v, ok := Get(jsonBytes, path...)
	if !ok {
		return 0, false
	}
	return v.Float64()
}

// validCompositeZeroAlloc validates RFC-8259 grammar of b in 0 heap allocations for nesting <= 64.
func validCompositeZeroAlloc(b []byte) bool {
	end, ok := validateValueSpan(b, 0, 0)
	return ok && skipWS(b, end) == len(b)
}

func validateStringSpan(b []byte, pos int) (int, bool) {
	if pos >= len(b) || b[pos] != '"' {
		return pos, false
	}
	for i := pos + 1; i < len(b); i++ {
		c := b[i]
		if c < 0x20 {
			return i, false
		}
		if c == '"' {
			return i + 1, true
		}
		if c == '\\' {
			i++
			if i >= len(b) {
				return i, false
			}
			switch b[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			case 'u':
				if i+4 >= len(b) {
					return i, false
				}
				if _, ok := parseHex4(b[i+1 : i+5]); !ok {
					return i, false
				}
				i += 4
			default:
				return i, false
			}
		}
	}
	return len(b), false
}

func validateValueSpan(b []byte, pos, depth int) (int, bool) {
	if depth > 64 {
		endSub, ok := skipValueFast(b, pos)
		if !ok || !json.Valid(b[pos:endSub]) {
			return pos, false
		}
		return endSub, true
	}
	pos = skipWS(b, pos)
	if pos >= len(b) {
		return pos, false
	}
	switch b[pos] {
	case '"':
		return validateStringSpan(b, pos)
	case '{':
		pos = skipWS(b, pos+1)
		if pos < len(b) && b[pos] == '}' {
			return pos + 1, true
		}
		for pos < len(b) {
			nxt, ok := validateStringSpan(b, pos)
			if !ok {
				return nxt, false
			}
			pos = skipWS(b, nxt)
			if pos >= len(b) || b[pos] != ':' {
				return pos, false
			}
			endV, okV := validateValueSpan(b, pos+1, depth+1)
			if !okV {
				return endV, false
			}
			pos = skipWS(b, endV)
			if pos >= len(b) {
				return pos, false
			}
			if b[pos] == '}' {
				return pos + 1, true
			}
			if b[pos] != ',' {
				return pos, false
			}
			pos = skipWS(b, pos+1)
			if pos >= len(b) || b[pos] == '}' {
				return pos, false
			}
		}
		return len(b), false
	case '[':
		pos = skipWS(b, pos+1)
		if pos < len(b) && b[pos] == ']' {
			return pos + 1, true
		}
		for pos < len(b) {
			endV, okV := validateValueSpan(b, pos, depth+1)
			if !okV {
				return endV, false
			}
			pos = skipWS(b, endV)
			if pos >= len(b) {
				return pos, false
			}
			if b[pos] == ']' {
				return pos + 1, true
			}
			if b[pos] != ',' {
				return pos, false
			}
			pos = skipWS(b, pos+1)
			if pos >= len(b) || b[pos] == ']' {
				return pos, false
			}
		}
		return len(b), false
	case 't':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "true" && isJSONTerm(b, pos+4) {
			return pos + 4, true
		}
		return pos, false
	case 'f':
		if pos+5 <= len(b) && string(b[pos:pos+5]) == "false" && isJSONTerm(b, pos+5) {
			return pos + 5, true
		}
		return pos, false
	case 'n':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "null" && isJSONTerm(b, pos+4) {
			return pos + 4, true
		}
		return pos, false
	default:
		return scanJSONNumberEnd(b, pos)
	}
}

// Validate checks full RFC-8259 validity of jsonBytes when strict validation is requested.
func Validate(jsonBytes []byte) bool {
	return json.Valid(jsonBytes)
}
