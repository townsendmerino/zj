// Package zj implements a zero-dependency, multi-core SIMD-accelerated streaming JSON, JSONL,
// CSV, and TSV query, filter, projection, and vectorized aggregation engine.
package zj

import (
	"encoding/binary"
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

const (
	swarLo01 = 0x0101010101010101
	swarHi80 = 0x8080808080808080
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

// Value is a zero-allocation 40-byte view over a raw JSON or tabular field slice.
type Value struct {
	raw       []byte
	num       float64
	kind      Kind
	hasEsc    bool // JSON backslash escape or CSV doubled-quote escape present in raw
	isCSV     bool // CSV doubled-quote "" escaping instead of JSON backslash
	hasNum    bool // num is already parsed (synthetic arithmetic/aggregation result)
	boolVal   bool
	isCompact bool // raw is guaranteed compact valid JSON without unescaped control chars
}

func MissingValue() Value                 { return Value{kind: KindMissing} }
func NullValue() Value                    { return Value{kind: KindNull, raw: []byte("null")} }
func BoolValue(v bool) Value              { return Value{kind: KindBool, boolVal: v} }
func FloatValue(v float64) Value          { return Value{kind: KindNumber, num: v, hasNum: true} }
func SyntheticStringValue(s []byte) Value { return Value{kind: KindString, raw: s} }

func compactObjectValue(raw []byte) Value {
	return Value{kind: KindObject, raw: raw, isCompact: true}
}

func compactArrayValue(raw []byte) Value {
	return Value{kind: KindArray, raw: raw, isCompact: true}
}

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

// Float64 parses or returns the numeric value of v.
func (v Value) Float64() (float64, bool) {
	if v.hasNum {
		return v.num, true
	}
	if v.kind != KindNumber {
		return 0, false
	}
	return parseFastFloat(v.raw)
}

// Int64 parses or returns the signed 64-bit integer value of v.
func (v Value) Int64() (int64, bool) {
	if v.kind != KindNumber {
		return 0, false
	}
	if len(v.raw) > 0 {
		return parseFastInt(v.raw)
	}
	if v.hasNum && v.num >= -9223372036854775808.0 && v.num < 9223372036854775808.0 {
		iv := int64(v.num)
		if float64(iv) == v.num {
			return iv, true
		}
	}
	return 0, false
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
	if v.kind != KindString {
		return "", false
	}
	if !v.hasEsc {
		return string(v.raw), true
	}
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
		if len(v.raw) > 0 && (!v.hasNum || v.isCSV) {
			return append(dst, v.raw...)
		}
		if math.IsNaN(v.num) || math.IsInf(v.num, 0) {
			return append(dst, "null"...)
		}
		if v.num == 0 && math.Signbit(v.num) {
			return append(dst, '-', '0')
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
		} else if !v.hasEsc {
			return appendQuotedJSONString(dst, v.raw)
		}
		var tmp [256]byte
		plain, ok := v.StringBytes(tmp[:0])
		if !ok {
			return appendQuotedJSONString(dst, v.raw)
		}
		return appendQuotedJSONString(dst, plain)
	case KindObject, KindArray:
		if v.isCompact {
			return append(dst, v.raw...)
		}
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

// swarNeedEscapeMask detects any byte < 0x20, '"', or '\\' across 8 bytes in parallel.
func swarNeedEscapeMask(w uint64) uint64 {
	wc := w & 0xE0E0E0E0E0E0E0E0
	xq := w ^ 0x2222222222222222
	xb := w ^ 0x5C5C5C5C5C5C5C5C
	mc := (wc - swarLo01) & ^wc & swarHi80
	mq := (xq - swarLo01) & ^xq & swarHi80
	mb := (xb - swarLo01) & ^xb & swarHi80
	return mc | mq | mb
}

func isCleanJSONStringInner(b []byte) bool {
	var hiBits uint64
	i := 0
	for i+8 <= len(b) {
		w := binary.LittleEndian.Uint64(b[i:])
		if swarNeedEscapeMask(w) != 0 {
			return false
		}
		hiBits |= w
		i += 8
	}
	var tailHi byte
	for ; i < len(b); i++ {
		c := b[i]
		if c < 0x20 || c == '"' || c == '\\' {
			return false
		}
		tailHi |= c
	}
	if ((hiBits & swarHi80) | uint64(tailHi&0x80)) != 0 {
		return utf8.Valid(b)
	}
	return true
}

func appendQuotedJSONString(dst, s []byte) []byte {
	dst = append(dst, '"')
	start := 0
	i := 0
	for i+8 <= len(s) {
		m := swarNeedEscapeMask(binary.LittleEndian.Uint64(s[i:]))
		if m == 0 {
			i += 8
			continue
		}
		i += bits.TrailingZeros64(m) >> 3
		if i > start {
			dst = append(dst, s[start:i]...)
		}
		dst = appendEscapedJSONByte(dst, s[i])
		i++
		start = i
	}
	for ; i < len(s); i++ {
		c := s[i]
		if c >= 0x20 && c != '"' && c != '\\' {
			continue
		}
		if i > start {
			dst = append(dst, s[start:i]...)
		}
		dst = appendEscapedJSONByte(dst, c)
		start = i + 1
	}
	if start < len(s) {
		dst = append(dst, s[start:]...)
	}
	return append(dst, '"')
}

func appendEscapedJSONByte(dst []byte, c byte) []byte {
	switch c {
	case '"':
		return append(dst, '\\', '"')
	case '\\':
		return append(dst, '\\', '\\')
	case '\b':
		return append(dst, '\\', 'b')
	case '\f':
		return append(dst, '\\', 'f')
	case '\n':
		return append(dst, '\\', 'n')
	case '\r':
		return append(dst, '\\', 'r')
	case '\t':
		return append(dst, '\\', 't')
	default:
		const hex = "0123456789abcdef"
		return append(dst, '\\', 'u', '0', '0', hex[c>>4], hex[c&0x0f])
	}
}

// appendCompactJSON strips unquoted JSON whitespace and escapes any raw control characters
// using contiguous bulk span copies (a single memmove on already-compact JSON).
func appendCompactJSON(dst, raw []byte) []byte {
	start := 0
	i := 0
	n := len(raw)
	for i < n {
		c := raw[i]
		if c == '"' {
			i++
			for i+8 <= n {
				m := swarNeedEscapeMask(binary.LittleEndian.Uint64(raw[i:]))
				if m == 0 {
					i += 8
					continue
				}
				i += bits.TrailingZeros64(m) >> 3
				break
			}
			for i < n {
				sc := raw[i]
				if sc < 0x20 {
					if i > start {
						dst = append(dst, raw[start:i]...)
					}
					dst = appendEscapedJSONByte(dst, sc)
					i++
					start = i
					continue
				}
				if sc == '\\' {
					if i+1 < n {
						if raw[i+1] < 0x20 {
							i++
							continue
						}
						i += 2
						continue
					}
					i++
					break
				}
				i++
				if sc == '"' {
					break
				}
			}
			continue
		}
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			if i > start {
				dst = append(dst, raw[start:i]...)
			}
			i++
			for i < n && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n') {
				i++
			}
			start = i
			continue
		}
		i++
	}
	if start < n {
		dst = append(dst, raw[start:]...)
	}
	return dst
}

// parsePureInt64 parses a decimal integer [+-]?[0-9]+ in a single pass with zero allocations,
// returning false on empty inputs, fractional/scientific notation, non-digits, or int64 overflow.
func parsePureInt64(b []byte) (int64, bool) {
	if len(b) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	c0 := b[0]
	if c0 == '-' {
		neg = true
		i = 1
	} else if c0 == '+' {
		i = 1
	} else if c0 < '0' || c0 > '9' {
		return 0, false
	}
	if i >= len(b) {
		return 0, false
	}
	limit := uint64(math.MaxInt64)
	if neg {
		limit = 1 << 63
	}
	var acc uint64
	for ; i < len(b); i++ {
		d := b[i] - '0'
		if d > 9 {
			return 0, false
		}
		if acc > (1<<63)/10 {
			return 0, false
		}
		next := acc*10 + uint64(d)
		if next > limit {
			return 0, false
		}
		acc = next
	}
	if neg {
		if acc == 1<<63 {
			return math.MinInt64, true
		}
		return -int64(acc), true
	}
	return int64(acc), true
}

func parseFastInt(b []byte) (int64, bool) {
	if len(b) == 0 {
		return 0, false
	}
	c0 := b[0]
	if (c0 < '0' || c0 > '9') && c0 != '-' && c0 != '+' {
		return 0, false
	}
	if iv, ok := parsePureInt64(b); ok {
		return iv, true
	}
	// Check whether b is fractional/scientific (e.g. 1e5) rather than an out-of-range integer or non-numeric string:
	hasFloatMarker := false
	i := 0
	if c0 == '-' || c0 == '+' {
		i = 1
	}
	for ; i < len(b); i++ {
		c := b[i]
		if c >= '0' && c <= '9' {
			continue
		}
		if c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' {
			hasFloatMarker = true
			continue
		}
		return 0, false
	}
	if !hasFloatMarker {
		return 0, false
	}
	f, ok := parseFastFloat(b)
	if ok && f >= -9223372036854775808.0 && f < 9223372036854775808.0 && float64(int64(f)) == f {
		return int64(f), true
	}
	return 0, false
}

// Exact IEEE-754 float64 powers of 10 from 10^0 through 10^22 (Clinger fast path).
var pow10Table22 = [...]float64{
	1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
	1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
	1e20, 1e21, 1e22,
}

// parseFastFloat parses integers, fixed-decimal floats, and scientific notation in zero allocations
// via Clinger's exact 10^22 fast path, rejecting non-numeric strings immediately with 0 heap allocs.
func parseFastFloat(b []byte) (float64, bool) {
	n := len(b)
	if n == 0 {
		return 0, false
	}
	i := 0
	neg := false
	c0 := b[0]
	if c0 == '-' {
		neg = true
		i = 1
	} else if c0 == '+' {
		i = 1
	} else if (c0 < '0' || c0 > '9') && c0 != '.' {
		return 0, false
	}
	if i >= n {
		return 0, false
	}

	var mant uint64
	totalDigits := 0
	sigDigits := 0
	exp10 := 0
	seenDot := false
	mantOverflow := false

	for i < n {
		c := b[i]
		if c >= '0' && c <= '9' {
			totalDigits++
			d := uint64(c - '0')
			if mant != 0 || d != 0 {
				sigDigits++
				if sigDigits <= 15 {
					mant = mant*10 + d
					if seenDot {
						exp10--
					}
				} else {
					mantOverflow = true
					if !seenDot {
						exp10++
					}
				}
			} else if seenDot {
				exp10--
			}
			i++
			continue
		}
		if c == '.' && !seenDot {
			seenDot = true
			i++
			continue
		}
		if c == 'e' || c == 'E' {
			break
		}
		return 0, false
	}
	if totalDigits == 0 {
		return 0, false
	}

	if i < n {
		// Parse scientific exponent [eE][+-]?[0-9]+
		i++ // skip 'e' or 'E'
		if i >= n {
			return 0, false
		}
		expNeg := false
		if b[i] == '-' {
			expNeg = true
			i++
		} else if b[i] == '+' {
			i++
		}
		if i >= n || b[i] < '0' || b[i] > '9' {
			return 0, false
		}
		sciExp := 0
		for ; i < n; i++ {
			c := b[i]
			if c < '0' || c > '9' {
				return 0, false
			}
			if sciExp < 10000 {
				sciExp = sciExp*10 + int(c-'0')
			}
		}
		if expNeg {
			exp10 -= sciExp
		} else {
			exp10 += sciExp
		}
	}

	if mant == 0 {
		if neg {
			return math.Copysign(0, -1), true
		}
		return 0, true
	}

	if !mantOverflow && mant <= 9007199254740991 && exp10 >= -22 && exp10 <= 22 {
		res := float64(mant)
		if exp10 > 0 {
			res *= pow10Table22[exp10]
		} else if exp10 < 0 {
			res /= pow10Table22[-exp10]
		}
		if neg {
			res = -res
		}
		return res, true
	}

	f, err := strconv.ParseFloat(string(b), 64)
	if errors.Is(err, strconv.ErrRange) && math.IsInf(f, 0) {
		if f < 0 {
			return -math.MaxFloat64, true
		}
		return math.MaxFloat64, true
	}
	return f, (err == nil || (f == 0 && errors.Is(err, strconv.ErrRange))) && !math.IsNaN(f) && !math.IsInf(f, 0)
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

// skipWS advances pos past JSON whitespace (' ', '\t', '\r', '\n') with a 1-compare compact fast exit.
func skipWS(b []byte, pos int) int {
	if pos < len(b) && b[pos] > ' ' {
		return pos
	}
	for pos < len(b) {
		c := b[pos]
		if c != ' ' && c != '\t' && c != '\r' && c != '\n' {
			return pos
		}
		pos++
	}
	return pos
}

// scanString scans a quoted JSON string starting at b[pos] == '"' using inline 8-byte SWAR
// simultaneous '"' and '\\' detection, returning the inner bytes, escape flag, and next offset.
func scanString(b []byte, pos int) (inner []byte, hasEsc bool, next int, ok bool) {
	n := len(b)
	if pos >= n || b[pos] != '"' {
		return nil, false, pos, false
	}
	start := pos + 1
	i := start
	for i+8 <= n {
		w := binary.LittleEndian.Uint64(b[i:])
		xq := w ^ 0x2222222222222222
		xb := w ^ 0x5C5C5C5C5C5C5C5C
		mq := (xq - swarLo01) & ^xq & swarHi80
		mb := (xb - swarLo01) & ^xb & swarHi80
		if (mq | mb) == 0 {
			i += 8
			continue
		}
		if mq != 0 && (mb == 0 || bits.TrailingZeros64(mq) < bits.TrailingZeros64(mb)) {
			qPos := i + (bits.TrailingZeros64(mq) >> 3)
			return b[start:qPos], hasEsc, qPos + 1, true
		}
		bPos := i + (bits.TrailingZeros64(mb) >> 3)
		hasEsc = true
		if bPos+1 >= n {
			return nil, false, n, false
		}
		i = bPos + 2
	}
	for i < n {
		c := b[i]
		if c == '"' {
			return b[start:i], hasEsc, i + 1, true
		}
		if c == '\\' {
			hasEsc = true
			i += 2
			if i > n {
				return nil, false, n, false
			}
			continue
		}
		i++
	}
	return nil, false, n, false
}

// skipComposite skips a balanced '{...}' or '[...]' starting at b[pos], accelerating
// nested objects/arrays (>= 128 bytes) with 64-byte SIMD ClassifySkipBlock64 bitmasks.
func skipComposite(b []byte, pos int) (int, bool) {
	n := len(b)
	if pos >= n || (b[pos] != '{' && b[pos] != '[') {
		return pos, false
	}
	wantClose := b[pos] + 2 // '{'+2 == '}', '['+2 == ']'
	if n-pos < 128 {
		depth := 1
		kindStack := uint64((b[pos] >> 5) & 1)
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
				kindStack = (kindStack << 1) | uint64((c>>5)&1)
				depth++
			} else if c == '}' || c == ']' {
				if (kindStack & 1) != uint64((c>>5)&1) {
					return i, false
				}
				kindStack >>= 1
				depth--
				if depth == 0 {
					return i + 1, true
				}
			}
			i++
		}
		return n, false
	}

	depth := 0
	var st simd.ScanState
	i := pos
	for i+64 <= n {
		blk := (*[64]byte)(b[i : i+64])
		masks := simd.ClassifySkipBlock64(blk)
		inStr, openM, closeM := simd.ResolveSkipBlock(masks, &st)
		if (masks.Backsl &^ inStr) != 0 {
			return i, false
		}
		both := openM | closeM
		if both == 0 {
			i += 64
			continue
		}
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
					if b[i+bit] != wantClose {
						return i + bit, false
					}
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
		masks := simd.ClassifySkipTail(b[i:])
		inStr, openM, closeM := simd.ResolveSkipBlock(masks, &st)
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
					if b[i+bit] != wantClose {
						return i + bit, false
					}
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
	v, isComp, end, ok := parseAtLazyComposite(b, pos)
	if !ok {
		return MissingValue(), end, false
	}
	if isComp && !validCompositeZeroAlloc(v.raw) {
		return MissingValue(), end, false
	}
	return v, end, true
}

// parseAtLazyComposite parses a JSON value at b[pos], deferring validCompositeZeroAlloc on '{...}'/'[...]'.
func parseAtLazyComposite(b []byte, pos int) (val Value, isComposite bool, next int, ok bool) {
	pos = skipWS(b, pos)
	if pos >= len(b) {
		return MissingValue(), false, pos, false
	}
	switch b[pos] {
	case '"':
		inner, hasEsc, nxt, okS := scanString(b, pos)
		if !okS {
			return MissingValue(), false, nxt, false
		}
		return Value{kind: KindString, raw: inner, hasEsc: hasEsc}, false, nxt, true

	case '{':
		end, okC := skipComposite(b, pos)
		if !okC {
			return MissingValue(), false, end, false
		}
		return Value{kind: KindObject, raw: b[pos:end]}, true, end, true

	case '[':
		end, okC := skipComposite(b, pos)
		if !okC {
			return MissingValue(), false, end, false
		}
		return Value{kind: KindArray, raw: b[pos:end]}, true, end, true

	case 't':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "true" && isJSONTerm(b, pos+4) {
			return BoolValue(true), false, pos + 4, true
		}
		return MissingValue(), false, pos, false

	case 'f':
		if pos+5 <= len(b) && string(b[pos:pos+5]) == "false" && isJSONTerm(b, pos+5) {
			return BoolValue(false), false, pos + 5, true
		}
		return MissingValue(), false, pos, false

	case 'n':
		if pos+4 <= len(b) && string(b[pos:pos+4]) == "null" && isJSONTerm(b, pos+4) {
			return NullValue(), false, pos + 4, true
		}
		return MissingValue(), false, pos, false

	default:
		end, okN := scanJSONNumberEnd(b, pos)
		if !okN {
			return MissingValue(), false, pos, false
		}
		return Value{kind: KindNumber, raw: b[pos:end]}, false, end, true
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
	c := b[pos]
	return c == ',' || c == '}' || c == ']' || c == ' ' || c == '\n' || c == '\r' || c == '\t'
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
	return keyMatchesEscaped(rawInner, want)
}

func keyMatchesEscaped(rawInner []byte, want string) bool {
	var stack [128]byte
	u, ok := unescapeJSONString(rawInner, stack[:0])
	return ok && len(u) == len(want) && string(u) == want
}

// LookupObjectKey finds a field key inside a JSON object view in zero allocations
// (matching jq's last-duplicate-key-wins semantics), skipping non-matching subtrees with SIMD bitmasks.
func LookupObjectKey(objBytes []byte, key string) (Value, bool) {
	v, isComp, _, ok := lookupObjectKeyLazy(objBytes, key)
	if !ok {
		return MissingValue(), false
	}
	if isComp && !validCompositeZeroAlloc(v.raw) {
		return MissingValue(), false
	}
	return v, true
}

func lookupObjectKeyLazy(objBytes []byte, key string) (Value, bool, int, bool) {
	pos := skipWS(objBytes, 0)
	if pos >= len(objBytes) || objBytes[pos] != '{' {
		return MissingValue(), false, pos, false
	}
	pos = skipWS(objBytes, pos+1)
	if pos < len(objBytes) && objBytes[pos] == '}' {
		return MissingValue(), false, pos + 1, false
	}
	var foundVal Value
	foundComp := false
	found := false
	for pos < len(objBytes) {
		kInner, kEsc, nxt, ok := scanString(objBytes, pos)
		if !ok {
			return MissingValue(), false, pos, false
		}
		pos = skipWS(objBytes, nxt)
		if pos >= len(objBytes) || objBytes[pos] != ':' {
			return MissingValue(), false, pos, false
		}
		pos = skipWS(objBytes, pos+1)
		var endV int
		var okV bool
		if keyMatches(kInner, kEsc, key) {
			foundVal, foundComp, endV, okV = parseAtLazyComposite(objBytes, pos)
			if !okV {
				return MissingValue(), false, pos, false
			}
			found = true
		} else {
			endV, okV = skipValueFast(objBytes, pos)
			if !okV {
				return MissingValue(), false, pos, false
			}
		}
		pos = skipWS(objBytes, endV)
		if pos >= len(objBytes) {
			return MissingValue(), false, pos, false
		}
		if objBytes[pos] == '}' {
			if !found {
				return MissingValue(), false, pos + 1, false
			}
			return foundVal, foundComp, pos + 1, true
		}
		if objBytes[pos] != ',' {
			return MissingValue(), false, pos, false
		}
		pos = skipWS(objBytes, pos+1)
		if pos >= len(objBytes) || objBytes[pos] == '}' {
			return MissingValue(), false, pos, false
		}
	}
	return MissingValue(), false, len(objBytes), false
}

func lookupObjectOrdinal(objBytes []byte, idx int) (Value, bool) {
	if idx < 0 {
		return MissingValue(), false
	}
	pos := skipWS(objBytes, 0)
	if pos >= len(objBytes) || objBytes[pos] != '{' {
		return MissingValue(), false
	}
	pos = skipWS(objBytes, pos+1)
	if pos < len(objBytes) && objBytes[pos] == '}' {
		return MissingValue(), false
	}
	cur := 0
	for pos < len(objBytes) {
		_, _, nxt, ok := scanString(objBytes, pos)
		if !ok {
			return MissingValue(), false
		}
		pos = skipWS(objBytes, nxt)
		if pos >= len(objBytes) || objBytes[pos] != ':' {
			return MissingValue(), false
		}
		pos = skipWS(objBytes, pos+1)
		if cur == idx {
			v, isComp, endV, okV := parseAtLazyComposite(objBytes, pos)
			if !okV {
				return MissingValue(), false
			}
			nxtPos := skipWS(objBytes, endV)
			if nxtPos >= len(objBytes) || (objBytes[nxtPos] != '}' && objBytes[nxtPos] != ',') {
				return MissingValue(), false
			}
			if isComp && !validCompositeZeroAlloc(v.raw) {
				return MissingValue(), false
			}
			return v, true
		}
		endV, okV := skipValueFast(objBytes, pos)
		if !okV {
			return MissingValue(), false
		}
		cur++
		pos = skipWS(objBytes, endV)
		if pos >= len(objBytes) || objBytes[pos] == '}' || objBytes[pos] != ',' {
			return MissingValue(), false
		}
		pos = skipWS(objBytes, pos+1)
		if pos >= len(objBytes) || objBytes[pos] == '}' {
			return MissingValue(), false
		}
	}
	return MissingValue(), false
}

// LookupArrayIndex extracts element idx (supports negative indices from end) from a JSON array view in 0 heap allocs.
func LookupArrayIndex(arrBytes []byte, idx int) (Value, bool) {
	v, isComp, ok := lookupArrayIndexLazy(arrBytes, idx)
	if !ok {
		return MissingValue(), false
	}
	if isComp && !validCompositeZeroAlloc(v.raw) {
		return MissingValue(), false
	}
	return v, true
}

func lookupArrayIndexLazy(arrBytes []byte, idx int) (Value, bool, bool) {
	pos := skipWS(arrBytes, 0)
	if pos >= len(arrBytes) || arrBytes[pos] != '[' {
		return MissingValue(), false, false
	}
	pos = skipWS(arrBytes, pos+1)
	if pos < len(arrBytes) && arrBytes[pos] == ']' {
		return MissingValue(), false, false
	}

	if idx >= 0 {
		cur := 0
		for pos < len(arrBytes) {
			if cur == idx {
				v, isComp, endV, ok := parseAtLazyComposite(arrBytes, pos)
				if !ok {
					return MissingValue(), false, false
				}
				nxt := skipWS(arrBytes, endV)
				if nxt >= len(arrBytes) || (arrBytes[nxt] != ']' && arrBytes[nxt] != ',') {
					return MissingValue(), false, false
				}
				return v, isComp, true
			}
			endV, ok := skipValueFast(arrBytes, pos)
			if !ok {
				return MissingValue(), false, false
			}
			cur++
			pos = skipWS(arrBytes, endV)
			if pos >= len(arrBytes) || arrBytes[pos] == ']' || arrBytes[pos] != ',' {
				return MissingValue(), false, false
			}
			pos = skipWS(arrBytes, pos+1)
			if pos >= len(arrBytes) || arrBytes[pos] == ']' {
				return MissingValue(), false, false
			}
		}
		return MissingValue(), false, false
	}

	// Negative index: zero-alloc [16]int ring buffer for [-16..-1], or 2-pass count for < -16.
	if idx >= -16 {
		var ring [16]int
		count := 0
		for pos < len(arrBytes) {
			ring[count&15] = pos
			endV, ok := skipValueFast(arrBytes, pos)
			if !ok {
				return MissingValue(), false, false
			}
			count++
			pos = skipWS(arrBytes, endV)
			if pos >= len(arrBytes) {
				return MissingValue(), false, false
			}
			if arrBytes[pos] == ']' {
				target := count + idx
				if target < 0 {
					return MissingValue(), false, false
				}
				v, isComp, _, okP := parseAtLazyComposite(arrBytes, ring[target&15])
				return v, isComp, okP
			}
			if arrBytes[pos] != ',' {
				return MissingValue(), false, false
			}
			pos = skipWS(arrBytes, pos+1)
			if pos >= len(arrBytes) || arrBytes[pos] == ']' {
				return MissingValue(), false, false
			}
		}
		return MissingValue(), false, false
	}

	startPos := pos
	count := 0
	for pos < len(arrBytes) {
		endV, ok := skipValueFast(arrBytes, pos)
		if !ok {
			return MissingValue(), false, false
		}
		count++
		pos = skipWS(arrBytes, endV)
		if pos >= len(arrBytes) {
			return MissingValue(), false, false
		}
		if arrBytes[pos] == ']' {
			break
		}
		if arrBytes[pos] != ',' {
			return MissingValue(), false, false
		}
		pos = skipWS(arrBytes, pos+1)
		if pos >= len(arrBytes) || arrBytes[pos] == ']' {
			return MissingValue(), false, false
		}
	}
	target := count + idx
	if target < 0 || target >= count {
		return MissingValue(), false, false
	}
	pos = startPos
	for cur := 0; cur < target; cur++ {
		endV, _ := skipValueFast(arrBytes, pos)
		pos = skipWS(arrBytes, skipWS(arrBytes, endV)+1)
	}
	v, isComp, _, ok := parseAtLazyComposite(arrBytes, pos)
	return v, isComp, ok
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

func parseStepIndex(s string) (int, bool) {
	if len(s) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	if s[0] == '-' {
		neg = true
		i = 1
	} else if s[0] == '+' {
		i = 1
	}
	if i >= len(s) {
		return 0, false
	}
	limit := uint64(math.MaxInt)
	if neg {
		limit = uint64(math.MaxInt) + 1
	}
	var acc uint64
	for ; i < len(s); i++ {
		d := s[i] - '0'
		if d > 9 || acc > limit/10 {
			return 0, false
		}
		next := acc*10 + uint64(d)
		if next > limit {
			return 0, false
		}
		acc = next
	}
	if neg {
		if acc == uint64(math.MaxInt)+1 {
			return math.MinInt, true
		}
		return -int(acc), true
	}
	return int(acc), true
}

func validEscapedJSONStringInner(b []byte) bool {
	n := len(b)
	var hiBits uint64
	i := 0
	for i+8 <= n {
		w := binary.LittleEndian.Uint64(b[i:])
		m := swarNeedEscapeMask(w)
		if m == 0 {
			hiBits |= w
			i += 8
			continue
		}
		tz := bits.TrailingZeros64(m)
		if tz >= 8 {
			hiBits |= w & ((uint64(1) << uint(tz&^7)) - 1)
		}
		i += tz >> 3
		c := b[i]
		if c < 0x20 || c == '"' {
			return false
		}
		i++
		if i >= n {
			return false
		}
		switch b[i] {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			i++
		case 'u':
			if i+4 >= n {
				return false
			}
			if _, ok := parseHex4(b[i+1 : i+5]); !ok {
				return false
			}
			i += 5
		default:
			return false
		}
	}
	var tailHi byte
	for ; i < n; i++ {
		c := b[i]
		if c < 0x20 || c == '"' {
			return false
		}
		if c == '\\' {
			i++
			if i >= n {
				return false
			}
			switch b[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			case 'u':
				if i+4 >= n {
					return false
				}
				if _, ok := parseHex4(b[i+1 : i+5]); !ok {
					return false
				}
				i += 4
			default:
				return false
			}
			continue
		}
		tailHi |= c
	}
	if ((hiBits & swarHi80) | uint64(tailHi&0x80)) != 0 {
		return utf8.Valid(b)
	}
	return true
}

func validStringValue(v Value) bool {
	if !v.hasEsc {
		return isCleanJSONStringInner(v.raw)
	}
	return validEscapedJSONStringInner(v.raw)
}

// Get extracts a nested JSON value along path steps in zero heap allocations, traversing intermediate
// containers lazily via SIMD structural bitmasks and validating only the terminal target value.
func Get(jsonBytes []byte, path ...string) (Value, bool) {
	jsonBytes = stripUTF8BOM(jsonBytes)
	if len(path) == 0 {
		cur, end, ok := parseAt(jsonBytes, 0)
		if !ok || skipWS(jsonBytes, end) != len(jsonBytes) {
			return MissingValue(), false
		}
		if cur.kind == KindString && !validStringValue(cur) {
			return MissingValue(), false
		}
		return cur, true
	}

	pos0 := skipWS(jsonBytes, 0)
	if pos0 >= len(jsonBytes) {
		return MissingValue(), false
	}

	var cur Value
	var isComp bool
	startStep := 0

	// Single-pass root object traversal: lookupObjectKeyLazy scans to the root closing '}' directly,
	// avoiding a redundant upfront full-document skipComposite pass!
	if jsonBytes[pos0] == '{' {
		nxt, nxtComp, endRel, okK := lookupObjectKeyLazy(jsonBytes[pos0:], path[0])
		if !okK || skipWS(jsonBytes, pos0+endRel) != len(jsonBytes) {
			return MissingValue(), false
		}
		cur, isComp = nxt, nxtComp
		startStep = 1
	} else {
		var end int
		var ok bool
		cur, isComp, end, ok = parseAtLazyComposite(jsonBytes, pos0)
		if !ok || skipWS(jsonBytes, end) != len(jsonBytes) {
			return MissingValue(), false
		}
	}

	for _, step := range path[startStep:] {
		switch cur.kind {
		case KindObject:
			nxt, nxtComp, _, okK := lookupObjectKeyLazy(cur.raw, step)
			if !okK {
				return MissingValue(), false
			}
			cur, isComp = nxt, nxtComp
		case KindArray:
			idx, okIdx := parseStepIndex(step)
			if !okIdx {
				return MissingValue(), false
			}
			nxt, nxtComp, okI := lookupArrayIndexLazy(cur.raw, idx)
			if !okI {
				return MissingValue(), false
			}
			cur, isComp = nxt, nxtComp
		default:
			return MissingValue(), false
		}
	}
	if isComp && !validCompositeZeroAlloc(cur.raw) {
		return MissingValue(), false
	}
	if cur.kind == KindString && !validStringValue(cur) {
		return MissingValue(), false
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

// validCompositeZeroAlloc validates RFC-8259 grammar of b in 0 heap allocations for nesting <= 1024.
func validCompositeZeroAlloc(b []byte) bool {
	end, ok := validateValueSpan(b, 0)
	return ok && skipWS(b, end) == len(b)
}

func scanValidString(b []byte, pos int) (inner []byte, hasEsc bool, next int, ok bool) {
	start := pos + 1
	if pos < len(b) && b[pos] == '"' && start+8 <= len(b) {
		w := binary.LittleEndian.Uint64(b[start:])
		m := swarNeedEscapeMask(w) | (w & swarHi80)
		if m != 0 {
			idx := start + (bits.TrailingZeros64(m) >> 3)
			if b[idx] == '"' {
				return b[start:idx], false, idx + 1, true
			}
		} else if start+16 <= len(b) {
			w2 := binary.LittleEndian.Uint64(b[start+8:])
			m2 := swarNeedEscapeMask(w2) | (w2 & swarHi80)
			if m2 != 0 {
				idx := start + 8 + (bits.TrailingZeros64(m2) >> 3)
				if b[idx] == '"' {
					return b[start:idx], false, idx + 1, true
				}
			}
		}
	}
	return scanValidStringSlow(b, pos)
}

func scanValidStringSlow(b []byte, pos int) (inner []byte, hasEsc bool, next int, ok bool) {
	n := len(b)
	if pos >= n || b[pos] != '"' {
		return nil, false, pos, false
	}
	start := pos + 1
	var hiBits uint64
	i := start
	for i+8 <= n {
		w := binary.LittleEndian.Uint64(b[i:])
		m := swarNeedEscapeMask(w)
		if m == 0 {
			hiBits |= w
			i += 8
			continue
		}
		tz := bits.TrailingZeros64(m)
		idx := i + (tz >> 3)
		c := b[idx]
		if c == '"' {
			if (w & swarHi80) != 0 {
				if tz >= 8 {
					hiBits |= w & ((uint64(1) << uint(tz&^7)) - 1)
				}
			}
			if (hiBits&swarHi80) != 0 && !utf8.Valid(b[start:idx]) {
				return nil, false, idx, false
			}
			return b[start:idx], hasEsc, idx + 1, true
		}
		if c < 0x20 {
			return nil, false, idx, false
		}
		if (w&swarHi80) != 0 && tz >= 8 {
			hiBits |= w & ((uint64(1) << uint(tz&^7)) - 1)
		}
		// c == '\\'
		hasEsc = true
		i = idx + 1
		if i >= n {
			return nil, false, n, false
		}
		switch b[i] {
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			i++
		case 'u':
			if i+4 >= n {
				return nil, false, n, false
			}
			if _, okH := parseHex4(b[i+1 : i+5]); !okH {
				return nil, false, i, false
			}
			i += 5
		default:
			return nil, false, i, false
		}
	}
	var tailHi byte
	for ; i < n; i++ {
		c := b[i]
		if c < 0x20 {
			return nil, false, i, false
		}
		if c == '"' {
			if ((hiBits&swarHi80)|uint64(tailHi&0x80)) != 0 && !utf8.Valid(b[start:i]) {
				return nil, false, i, false
			}
			return b[start:i], hasEsc, i + 1, true
		}
		if c == '\\' {
			hasEsc = true
			i++
			if i >= n {
				return nil, false, n, false
			}
			switch b[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			case 'u':
				if i+4 >= n {
					return nil, false, n, false
				}
				if _, okH := parseHex4(b[i+1 : i+5]); !okH {
					return nil, false, i, false
				}
				i += 4
			default:
				return nil, false, i, false
			}
			continue
		}
		tailHi |= c
	}
	return nil, false, n, false
}

func validateStringSpan(b []byte, pos int) (int, bool) {
	start := pos + 1
	if pos < len(b) && b[pos] == '"' && start+8 <= len(b) {
		w := binary.LittleEndian.Uint64(b[start:])
		m := swarNeedEscapeMask(w) | (w & swarHi80)
		if m != 0 {
			idx := start + (bits.TrailingZeros64(m) >> 3)
			if b[idx] == '"' {
				return idx + 1, true
			}
		} else if start+16 <= len(b) {
			w2 := binary.LittleEndian.Uint64(b[start+8:])
			m2 := swarNeedEscapeMask(w2) | (w2 & swarHi80)
			if m2 != 0 {
				idx := start + 8 + (bits.TrailingZeros64(m2) >> 3)
				if b[idx] == '"' {
					return idx + 1, true
				}
			}
		}
	}
	_, _, nxt, ok := scanValidStringSlow(b, pos)
	return nxt, ok
}

const (
	valObjKeyOrEnd uint8 = iota
	valObjKey
	valArrElemOrEnd
	valElem
)

func validateValueSpan(b []byte, pos int) (int, bool) {
	n := len(b)
	if pos < n && b[pos] <= ' ' {
		pos = skipWS(b, pos)
	}
	if pos >= n {
		return pos, false
	}

	var stack0 uint64
	depth := 0
	var state uint8

	switch b[pos] {
	case '"':
		return validateStringSpan(b, pos)
	case '{':
		stack0 = 1
		depth = 1
		pos++
		state = valObjKeyOrEnd
	case '[':
		stack0 = 0
		depth = 1
		pos++
		state = valArrElemOrEnd
	case 't':
		if pos+4 <= n && string(b[pos:pos+4]) == "true" && isJSONTerm(b, pos+4) {
			return pos + 4, true
		}
		return pos, false
	case 'f':
		if pos+5 <= n && string(b[pos:pos+5]) == "false" && isJSONTerm(b, pos+5) {
			return pos + 5, true
		}
		return pos, false
	case 'n':
		if pos+4 <= n && string(b[pos:pos+4]) == "null" && isJSONTerm(b, pos+4) {
			return pos + 4, true
		}
		return pos, false
	default:
		return scanJSONNumberEnd(b, pos)
	}

	for {
		switch state {
		case valObjKeyOrEnd:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			if b[pos] == '}' {
				depth--
				pos++
				if depth == 0 {
					return pos, true
				}
				goto afterValue
			}
			fallthrough

		case valObjKey:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n || b[pos] != '"' {
				return pos, false
			}
			{
				i := pos + 1
				doneKey := false
				for i+8 <= n {
					w := binary.LittleEndian.Uint64(b[i:])
					m := swarNeedEscapeMask(w) | (w & swarHi80)
					if m == 0 {
						i += 8
						continue
					}
					idx := i + (bits.TrailingZeros64(m) >> 3)
					if b[idx] == '"' {
						pos = idx + 1
						doneKey = true
					}
					break
				}
				if !doneKey {
					nxt, ok := validateStringSpan(b, pos)
					if !ok {
						return nxt, false
					}
					pos = nxt
				}
			}
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n || b[pos] != ':' {
				return pos, false
			}
			pos++
			state = valElem
			continue

		case valArrElemOrEnd:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			if b[pos] == ']' {
				depth--
				pos++
				if depth == 0 {
					return pos, true
				}
				goto afterValue
			}
			fallthrough

		case valElem:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			switch b[pos] {
			case '"':
				i := pos + 1
				doneStr := false
				for i+8 <= n {
					w := binary.LittleEndian.Uint64(b[i:])
					m := swarNeedEscapeMask(w) | (w & swarHi80)
					if m == 0 {
						i += 8
						continue
					}
					idx := i + (bits.TrailingZeros64(m) >> 3)
					if b[idx] == '"' {
						pos = idx + 1
						doneStr = true
					}
					break
				}
				if !doneStr {
					nxt, ok := validateStringSpan(b, pos)
					if !ok {
						return nxt, false
					}
					pos = nxt
				}
			case '{':
				if depth >= 64 {
					endSub, ok := validateDeepValueSpan(b, pos)
					if !ok {
						return pos, false
					}
					pos = endSub
					goto afterValue
				}
				stack0 |= uint64(1) << uint(depth)
				depth++
				pos++
				state = valObjKeyOrEnd
				continue
			case '[':
				if depth >= 64 {
					endSub, ok := validateDeepValueSpan(b, pos)
					if !ok {
						return pos, false
					}
					pos = endSub
					goto afterValue
				}
				stack0 &^= uint64(1) << uint(depth)
				depth++
				pos++
				state = valArrElemOrEnd
				continue
			case 't':
				if pos+4 > n || string(b[pos:pos+4]) != "true" || !isJSONTerm(b, pos+4) {
					return pos, false
				}
				pos += 4
			case 'f':
				if pos+5 > n || string(b[pos:pos+5]) != "false" || !isJSONTerm(b, pos+5) {
					return pos, false
				}
				pos += 5
			case 'n':
				if pos+4 > n || string(b[pos:pos+4]) != "null" || !isJSONTerm(b, pos+4) {
					return pos, false
				}
				pos += 4
			default:
				endN, okN := scanJSONNumberEnd(b, pos)
				if !okN {
					return pos, false
				}
				pos = endN
			}
		}

	afterValue:
		for {
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			if (stack0 & (uint64(1) << uint(depth-1))) != 0 {
				if b[pos] == ',' {
					pos++
					state = valObjKey
					break
				}
				if b[pos] == '}' {
					depth--
					pos++
					if depth == 0 {
						return pos, true
					}
					continue
				}
				return pos, false
			}
			if b[pos] == ',' {
				pos++
				state = valElem
				break
			}
			if b[pos] == ']' {
				depth--
				pos++
				if depth == 0 {
					return pos, true
				}
				continue
			}
			return pos, false
		}
	}
}

func validateDeepValueSpan(b []byte, pos int) (int, bool) {
	n := len(b)
	var extStack [16]uint64
	depth := 1
	var state uint8
	if b[pos] == '{' {
		extStack[0] = 1
		state = valObjKeyOrEnd
	} else {
		state = valArrElemOrEnd
	}
	pos++
	for {
		switch state {
		case valObjKeyOrEnd:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			if b[pos] == '}' {
				depth--
				pos++
				if depth == 0 {
					return pos, true
				}
				goto afterDeepValue
			}
			fallthrough
		case valObjKey:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n || b[pos] != '"' {
				return pos, false
			}
			{
				i := pos + 1
				doneKey := false
				for i+8 <= n {
					w := binary.LittleEndian.Uint64(b[i:])
					m := swarNeedEscapeMask(w) | (w & swarHi80)
					if m == 0 {
						i += 8
						continue
					}
					idx := i + (bits.TrailingZeros64(m) >> 3)
					if b[idx] == '"' {
						pos = idx + 1
						doneKey = true
					}
					break
				}
				if !doneKey {
					nxt, ok := validateStringSpan(b, pos)
					if !ok {
						return nxt, false
					}
					pos = nxt
				}
			}
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n || b[pos] != ':' {
				return pos, false
			}
			pos++
			state = valElem
			continue
		case valArrElemOrEnd:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			if b[pos] == ']' {
				depth--
				pos++
				if depth == 0 {
					return pos, true
				}
				goto afterDeepValue
			}
			fallthrough
		case valElem:
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			switch b[pos] {
			case '"':
				i := pos + 1
				doneStr := false
				for i+8 <= n {
					w := binary.LittleEndian.Uint64(b[i:])
					m := swarNeedEscapeMask(w) | (w & swarHi80)
					if m == 0 {
						i += 8
						continue
					}
					idx := i + (bits.TrailingZeros64(m) >> 3)
					if b[idx] == '"' {
						pos = idx + 1
						doneStr = true
					}
					break
				}
				if !doneStr {
					nxt, ok := validateStringSpan(b, pos)
					if !ok {
						return nxt, false
					}
					pos = nxt
				}
			case '{', '[':
				if depth >= 1024 {
					endSub, ok := skipValueFast(b, pos)
					if !ok || !json.Valid(b[pos:endSub]) || !utf8.Valid(b[pos:endSub]) {
						return pos, false
					}
					pos = endSub
					goto afterDeepValue
				}
				du := uint(depth)
				if b[pos] == '{' {
					extStack[du>>6] |= uint64(1) << (du & 63)
					state = valObjKeyOrEnd
				} else {
					extStack[du>>6] &^= uint64(1) << (du & 63)
					state = valArrElemOrEnd
				}
				depth++
				pos++
				continue
			case 't':
				if pos+4 > n || string(b[pos:pos+4]) != "true" || !isJSONTerm(b, pos+4) {
					return pos, false
				}
				pos += 4
			case 'f':
				if pos+5 > n || string(b[pos:pos+5]) != "false" || !isJSONTerm(b, pos+5) {
					return pos, false
				}
				pos += 5
			case 'n':
				if pos+4 > n || string(b[pos:pos+4]) != "null" || !isJSONTerm(b, pos+4) {
					return pos, false
				}
				pos += 4
			default:
				endN, okN := scanJSONNumberEnd(b, pos)
				if !okN {
					return pos, false
				}
				pos = endN
			}
		}

	afterDeepValue:
		for {
			if pos < n && b[pos] <= ' ' {
				pos = skipWS(b, pos)
			}
			if pos >= n {
				return n, false
			}
			du := uint(depth - 1)
			if (extStack[du>>6] & (uint64(1) << (du & 63))) != 0 {
				if b[pos] == ',' {
					pos++
					state = valObjKey
					break
				}
				if b[pos] == '}' {
					depth--
					pos++
					if depth == 0 {
						return pos, true
					}
					continue
				}
				return pos, false
			}
			if b[pos] == ',' {
				pos++
				state = valElem
				break
			}
			if b[pos] == ']' {
				depth--
				pos++
				if depth == 0 {
					return pos, true
				}
				continue
			}
			return pos, false
		}
	}
}

// Validate checks full RFC-8259 validity (including strict UTF-8 and optional leading UTF-8 BOM) of jsonBytes.
func Validate(jsonBytes []byte) bool {
	jsonBytes = stripUTF8BOM(jsonBytes)
	end, ok := validateValueSpan(jsonBytes, 0)
	return ok && skipWS(jsonBytes, end) == len(jsonBytes)
}
