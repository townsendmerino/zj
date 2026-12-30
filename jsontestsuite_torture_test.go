package zj_test

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/zj"
)

func TestJSONTestSuiteCanonical(t *testing.T) {
	qIdent, err := zj.Compile(`.`)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Canonical y_* cases (MUST accept in zj.Validate, zj.Get, and strict ExecuteBytes)
	acceptCases := []struct {
		name string
		raw  []byte
	}{
		{"y_array_arraysWithSpaces", []byte(`[[]   ]`)},
		{"y_array_empty-string", []byte(`[""]`)},
		{"y_array_empty", []byte(`[]`)},
		{"y_array_ending_with_newline", []byte("[\"a\"]\n")},
		{"y_array_false", []byte(`[false]`)},
		{"y_array_heterogeneous", []byte(`[null, 1, "1", {}]`)},
		{"y_array_null", []byte(`[null]`)},
		{"y_array_with_1_and_newline", []byte("[1\n]")},
		{"y_array_with_leading_space", []byte(` [1]`)},
		{"y_array_with_several_null", []byte(`[1,null,null,null,2]`)},
		{"y_array_with_trailing_space", []byte(`[2] `)},
		{"y_number_0e+1", []byte(`[0e+1]`)},
		{"y_number_0e1", []byte(`[0e1]`)},
		{"y_number_after_space", []byte(`[ 4]`)},
		{"y_number_double_close_to_zero", []byte(`[-0.000000000000000000000000000000000000000000000000000000000000000000000000000001]`)},
		{"y_number_int_with_exp", []byte(`[20e1]`)},
		{"y_number_minus_zero", []byte(`[-0]`)},
		{"y_number_negative_int", []byte(`[-123]`)},
		{"y_number_negative_one", []byte(`[-1]`)},
		{"y_number_negative_zero", []byte(`[-0.0]`)},
		{"y_number_real_capital_e", []byte(`[1E22]`)},
		{"y_number_real_capital_e_neg_exp", []byte(`[1E-2]`)},
		{"y_number_real_capital_e_pos_exp", []byte(`[1E+2]`)},
		{"y_number_real_exponent", []byte(`[123e45]`)},
		{"y_number_real_fraction_exponent", []byte(`[123.456e78]`)},
		{"y_number_real_neg_exp", []byte(`[1e-2]`)},
		{"y_number_real_pos_exponent", []byte(`[1e+2]`)},
		{"y_number_real_underflow", []byte(`[123e-10000000]`)},
		{"y_number_huge_pos_exp", []byte(`[1e9999]`)},
		{"y_number_huge_neg_exp", []byte(`[-1e9999]`)},
		{"y_number_simple_int", []byte(`[123]`)},
		{"y_number_simple_real", []byte(`[123.456789]`)},
		{"y_object_basic", []byte(`{"asd":"sdf"}`)},
		{"y_object_duplicated_key", []byte(`{"a":"b","a":"c"}`)},
		{"y_object_duplicated_key_and_value", []byte(`{"a":"b","a":"b"}`)},
		{"y_object_empty", []byte(`{}`)},
		{"y_object_empty_key", []byte(`{"":0}`)},
		{"y_object_escaped_null_in_key", []byte(`{"foo\u0000bar": 42}`)},
		{"y_object_extreme_numbers", []byte(`{ "min": -1.0e+28, "max": 1.0e+28 }`)},
		{"y_object_long_strings", []byte(`{"x":[{"id": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}], "id": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}`)},
		{"y_object_simple", []byte(`{"a":[]}`)},
		{"y_object_string_unicode", []byte(`{"title":"\u041f\u043e\u043b\u0442\u043e\u0440\u0430 \u0417\u0435\u043c\u043b\u0435\u043a\u043e\u043f\u0430" }`)},
		{"y_object_with_newlines", []byte("{\n\"a\": \"b\"\n}")},
		{"y_string_1_2_3_bytes_UTF-8_sequences", []byte(`["\u0060\u012a\u12AB"]`)},
		{"y_string_accepted_surrogate_pair", []byte(`["\uD801\udc37"]`)},
		{"y_string_accepted_surrogate_pairs", []byte(`["\ud83d\ude39\ud83d\udc8d"]`)},
		{"y_string_allowed_escapes", []byte(`["\"\\\/\b\f\n\r\t"]`)},
		{"y_string_backslash_and_u_escaped_zero", []byte(`["\\u0000"]`)},
		{"y_string_backslash_doublequotes", []byte(`["\""]`)},
		{"y_string_comments", []byte(`["a/*b*/c/*d//e"]`)},
		{"y_string_double_escape_a", []byte(`["\\a"]`)},
		{"y_string_double_escape_n", []byte(`["\\n"]`)},
		{"y_string_escaped_control_character", []byte(`["\u0012"]`)},
		{"y_string_in_array", []byte(`["asd"]`)},
		{"y_string_in_array_with_leading_space", []byte(`[ "asd"]`)},
		{"y_string_last_surrogates_1_and_2", []byte(`["\uDBFF\uDFFF"]`)},
		{"y_string_null_escape", []byte(`["\u0000"]`)},
		{"y_string_one-byte-utf-8", []byte(`["\u002c"]`)},
		{"y_string_pi", []byte(`["π"]`)},
		{"y_string_space", []byte(`" "`)},
		{"y_string_surrogates_U+1D11E", []byte(`["\uD834\uDd1e"]`)},
		{"y_string_three-byte-utf-8", []byte(`["\u0821"]`)},
		{"y_string_two-byte-utf-8", []byte(`["\u0123"]`)},
		{"y_string_u+2028_line_sep", []byte("[\"\u2028\"]")},
		{"y_string_u+2029_par_sep", []byte("[\"\u2029\"]")},
		{"y_string_uEscape", []byte(`["\u0061\u30af\u30EA\u30b9"]`)},
		{"y_string_uescaped_newline", []byte(`["new\u000Aline"]`)},
		{"y_string_utf8", []byte(`["€𝄞🚀"]`)},
		{"y_structure_lonely_false", []byte(`false`)},
		{"y_structure_lonely_int", []byte(`42`)},
		{"y_structure_lonely_negative_real", []byte(`-0.1`)},
		{"y_structure_lonely_null", []byte(`null`)},
		{"y_structure_lonely_string", []byte(`"asd"`)},
		{"y_structure_lonely_true", []byte(`true`)},
		{"y_structure_string_empty", []byte(`""`)},
		{"y_structure_trailing_newline", []byte("[\"a\"]\n")},
		{"y_structure_true_in_array", []byte(`[true]`)},
		{"y_structure_whitespace_array", []byte(" [] ")},
		{"y_structure_utf8_bom_object", []byte("\xEF\xBB\xBF{\"ok\":true}")},
	}

	for _, tc := range acceptCases {
		t.Run(tc.name, func(t *testing.T) {
			if !zj.Validate(tc.raw) {
				t.Fatalf("Validate(%q) = false, want true", tc.raw)
			}
			if _, ok := zj.Get(tc.raw); !ok {
				t.Fatalf("Get(%q) = false, want true", tc.raw)
			}
			var out bytes.Buffer
			if err := qIdent.ExecuteBytes(tc.raw, &out, zj.WithStrict(true), zj.WithFormat(zj.FormatJSON)); err != nil {
				t.Fatalf("ExecuteBytes(strict, %q) failed: %v", tc.raw, err)
			}
			if out.Len() == 0 {
				t.Fatalf("ExecuteBytes(%q) emitted empty output", tc.raw)
			}
		})
	}

	// 2. Canonical n_* cases (MUST reject in zj.Validate, zj.Get, and strict ExecuteBytes)
	rejectCases := []struct {
		name         string
		raw          []byte
		emptyForStrm bool // 0-record inputs ("" / whitespace / bare UTF-8 BOM) fail Validate & Get; stream emits 0 records
	}{
		// Numbers
		{"n_number_++", []byte(`[++1234]`), false},
		{"n_number_+1", []byte(`[+1]`), false},
		{"n_number_+Inf", []byte(`[+Inf]`), false},
		{"n_number_-01", []byte(`[-01]`), false},
		{"n_number_-1.0.", []byte(`[-1.0.]`), false},
		{"n_number_-2.", []byte(`[-2.]`), false},
		{"n_number_-NaN", []byte(`[-NaN]`), false},
		{"n_number_.-1", []byte(`[.-1]`), false},
		{"n_number_.2e-3", []byte(`[.2e-3]`), false},
		{"n_number_0.1.2", []byte(`[0.1.2]`), false},
		{"n_number_0.3e+", []byte(`[0.3e+]`), false},
		{"n_number_0.3e", []byte(`[0.3e]`), false},
		{"n_number_0.e1", []byte(`[0.e1]`), false},
		{"n_number_0_capital_E+", []byte(`[0E+]`), false},
		{"n_number_0_capital_E", []byte(`[0E]`), false},
		{"n_number_0e+", []byte(`[0e+]`), false},
		{"n_number_0e", []byte(`[0e]`), false},
		{"n_number_1.0e+", []byte(`[1.0e+]`), false},
		{"n_number_1.0e-", []byte(`[1.0e-]`), false},
		{"n_number_1.0e", []byte(`[1.0e]`), false},
		{"n_number_1eE2", []byte(`[1eE2]`), false},
		{"n_number_2.e+3", []byte(`[2.e+3]`), false},
		{"n_number_2.e-3", []byte(`[2.e-3]`), false},
		{"n_number_2.e3", []byte(`[2.e3]`), false},
		{"n_number_9.e+", []byte(`[9.e+]`), false},
		{"n_number_Inf", []byte(`[Inf]`), false},
		{"n_number_NaN", []byte(`[NaN]`), false},
		{"n_number_hex_1_digit", []byte(`[0x1]`), false},
		{"n_number_hex_2_digits", []byte(`[0x42]`), false},
		{"n_number_infinity", []byte(`[Infinity]`), false},
		{"n_number_invalid+-", []byte(`[0e+-1]`), false},
		{"n_number_leading_zero", []byte(`[01]`), false},
		{"n_number_minus_infinity", []byte(`[-Infinity]`), false},
		{"n_number_minus_sign_without_number", []byte(`[-]`), false},
		{"n_number_minus_space_1", []byte(`[- 1]`), false},
		{"n_number_real_without_fractional_part", []byte(`[1.]`), false},
		{"n_number_with_alpha", []byte(`[1.2a-3]`), false},
		{"n_number_with_leading_zero", []byte(`[012]`), false},
		{"n_number_bare_leading_zero", []byte(`01`), false},
		{"n_number_bare_plus", []byte(`+1`), false},
		{"n_number_bare_dot", []byte(`.5`), false},
		// Strings, escapes, & invalid UTF-8
		{"n_string_1_surrogate_then_escape", []byte(`["\uD800\"]`), false},
		{"n_string_1_surrogate_then_escape_u", []byte(`["\uD800\u"]`), false},
		{"n_string_1_surrogate_then_escape_u1", []byte(`["\uD800\u1"]`), false},
		{"n_string_1_surrogate_then_escape_u1x", []byte(`["\uD800\u1x"]`), false},
		{"n_string_accentuated_char_no_quotes", []byte(`[é]`), false},
		{"n_string_backslash_00", []byte("[\"\\\x00\"]"), false},
		{"n_string_escape_x", []byte(`["\x00"]`), false},
		{"n_string_escaped_backslash_bad", []byte(`["\\\"]`), false},
		{"n_string_escaped_ctrl_char_tab", []byte("[\"\\\t\"]"), false},
		{"n_string_incomplete_escape", []byte(`["\"]`), false},
		{"n_string_incomplete_escaped_character", []byte(`["\u00A"]`), false},
		{"n_string_incomplete_surrogate", []byte(`["\uD834\uDd"]`), false},
		{"n_string_invalid_backslash_esc", []byte(`["\a"]`), false},
		{"n_string_invalid_unicode_escape", []byte(`["\uqqqq"]`), false},
		{"n_string_invalid_utf-8_ff", []byte("[\"\xff\"]"), false},
		{"n_string_invalid_utf-8_fe_root", []byte("\"\xfe\""), false},
		{"n_string_invalid_utf-8_lone_cont", []byte("[\"\x80\"]"), false},
		{"n_string_invalid_utf-8_overlong", []byte("[\"\xc0\xaf\"]"), false},
		{"n_string_invalid_utf-8_cesu8_surrogate", []byte("[\"\xed\xa0\x80\"]"), false},
		{"n_string_invalid_utf-8_above_10ffff", []byte("[\"\xf4\x90\x80\x80\"]"), false},
		{"n_string_invalid_utf-8_with_escape", []byte("[\"valid\\n\xff\"]"), false},
		{"n_string_invalid_utf-8_long_swar", []byte("[\"0123456789abcdef\xff\"]"), false},
		{"n_string_invalid_utf-8_depth_70", []byte(strings.Repeat("[", 70) + "\"\xff\"" + strings.Repeat("]", 70)), false},
		{"n_string_single_doublequote", []byte(`"`), false},
		{"n_string_single_quote", []byte(`['single_quote']`), false},
		{"n_string_unescaped_newline", []byte("[\"new\nline\"]"), false},
		{"n_string_unescaped_tab", []byte("[\"\t\"]"), false},
		// Arrays, Objects, Structures, BOMs
		{"n_array_1_true_without_comma", []byte(`[1 true]`), false},
		{"n_array_colon_instead_of_comma", []byte(`["": 1]`), false},
		{"n_array_comma_after_close", []byte(`[""],`), false},
		{"n_array_comma_and_number", []byte(`[,1]`), false},
		{"n_array_double_comma", []byte(`[1,,2]`), false},
		{"n_array_double_extra_comma", []byte(`["x",,]`), false},
		{"n_array_extra_close", []byte(`["x"]]`), false},
		{"n_array_extra_comma", []byte(`["",]`), false},
		{"n_array_incomplete", []byte(`["x"`), false},
		{"n_array_just_comma", []byte(`[,]`), false},
		{"n_array_missing_value", []byte(`[   , ""]`), false},
		{"n_array_number_and_comma", []byte(`[1,]`), false},
		{"n_array_unclosed", []byte(`[1`), false},
		{"n_object_bad_value", []byte(`{"x": truth}`), false},
		{"n_object_bracket_key", []byte(`{[: "x"}`), false},
		{"n_object_comma_instead_of_colon", []byte(`{"x", null}`), false},
		{"n_object_double_colon", []byte(`{"x"::"b"}`), false},
		{"n_object_missing_colon", []byte(`{"a" b}`), false},
		{"n_object_missing_key", []byte(`{:"b"}`), false},
		{"n_object_missing_semicolon", []byte(`{"a" "b"}`), false},
		{"n_object_missing_value", []byte(`{"a":`), false},
		{"n_object_no-colon", []byte(`{"a"`), false},
		{"n_object_non_string_key", []byte(`{1:1}`), false},
		{"n_object_repeated_null_null", []byte(`{null:null,null:null}`), false},
		{"n_object_single_quote", []byte(`{'a':0}`), false},
		{"n_object_trailing_comma", []byte(`{"id":0,}`), false},
		{"n_object_two_commas_in_a_row", []byte(`{"a":"b",,"c":"d"}`), false},
		{"n_object_unquoted_key", []byte(`{a: "b"}`), false},
		{"n_structure_UTF8_BOM_no_data", []byte("\xEF\xBB\xBF"), true},
		{"n_structure_UTF16LE_BOM", []byte("\xFF\xFE{}"), false},
		{"n_structure_UTF16BE_BOM", []byte("\xFE\xFF{}"), false},
		{"n_structure_UTF32BE_BOM", []byte("\x00\x00\xFE\xFF{}"), false},
		{"n_structure_no_data", []byte(""), true},
		{"n_structure_whitespace_only", []byte(" \t\r\n "), true},
		{"n_structure_array_trailing_garbage", []byte(`[1]x`), false},
		{"n_structure_close_opened_array", []byte(`]`), false},
		{"n_structure_null-byte-outside-string", []byte("[\x00]"), false},
		{"n_structure_open_array_open_object", []byte(`[{`), false},
		{"n_structure_single_star", []byte(`*`), false},
		{"n_structure_trailing_hash", []byte(`{"a": true} #comment`), false},
		{"n_structure_mismatched_arr_obj", []byte(`[1, 2}`), false},
		{"n_structure_mismatched_obj_arr", []byte(`{"a": 1]`), false},
	}

	// Add all 32 raw ASCII control bytes 0x00..0x1F inside strings:
	for b := range 0x20 {
		raw := []byte{'[', '"', 'a', byte(b), 'b', '"', ']'}
		rejectCases = append(rejectCases, struct {
			name         string
			raw          []byte
			emptyForStrm bool
		}{
			name: fmt.Sprintf("n_string_raw_ctrl_0x%02x", b),
			raw:  raw,
		})
	}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			if zj.Validate(tc.raw) {
				t.Fatalf("Validate(%q) = true, want false", tc.raw)
			}
			if v, ok := zj.Get(tc.raw); ok {
				t.Fatalf("Get(%q) = (%v, true), want false", tc.raw, v)
			}
			if !tc.emptyForStrm {
				for _, fmtMode := range []zj.Format{zj.FormatJSON, zj.FormatJSONL} {
					err := qIdent.ExecuteBytes(tc.raw, io.Discard, zj.WithStrict(true), zj.WithFormat(fmtMode))
					if !errors.Is(err, zj.ErrSyntax) {
						t.Fatalf("ExecuteBytes(strict, fmt=%v, %q) err = %v, want ErrSyntax", fmtMode, tc.raw, err)
					}
				}
			}
		})
	}
}

func TestSurrogatesNULBytesClingerFloatsBOMsAndDepths(t *testing.T) {
	// 1. i_* lone & reversed UTF-16 surrogates decode cleanly to U+FFFD without crashing or corrupting neighbors:
	surrogateDoc := []byte(`{"hi":"\uD800","lo":"\uDC00","rev":"\uDE80\uD83D","hi_a":"\uD800A","pair":"\uD83D\uDE80"}` + "\n")
	if s, ok := zj.GetString(surrogateDoc, "hi"); !ok || s != "\uFFFD" {
		t.Fatalf("lone high surrogate = %q (%v), want U+FFFD", s, ok)
	}
	if s, ok := zj.GetString(surrogateDoc, "lo"); !ok || s != "\uFFFD" {
		t.Fatalf("lone low surrogate = %q (%v), want U+FFFD", s, ok)
	}
	if s, ok := zj.GetString(surrogateDoc, "rev"); !ok || s != "\uFFFD\uFFFD" {
		t.Fatalf("reversed surrogates = %q (%v), want U+FFFD U+FFFD", s, ok)
	}
	if s, ok := zj.GetString(surrogateDoc, "hi_a"); !ok || s != "\uFFFDA" {
		t.Fatalf("high surrogate + A = %q (%v), want U+FFFD + A", s, ok)
	}
	if s, ok := zj.GetString(surrogateDoc, "pair"); !ok || s != "🚀" {
		t.Fatalf("valid surrogate pair = %q (%v), want 🚀", s, ok)
	}

	// 2. \u0000 NUL bytes in keys, values, group_by, and sort_by (both <= 8B inline prefix and > 8B arena tail):
	nulKeyDoc := []byte(`{"k\u0000a":11,"k\u0000b":22}` + "\n")
	if v, ok := zj.GetInt(nulKeyDoc, "k\x00a"); !ok || v != 11 {
		t.Fatalf("GetInt(k\\x00a) = %d, %v; want 11, true", v, ok)
	}
	if v, ok := zj.GetInt(nulKeyDoc, "k\x00b"); !ok || v != 22 {
		t.Fatalf("GetInt(k\\x00b) = %d, %v; want 22, true", v, ok)
	}

	nulRows := strings.Join([]string{
		`{"id":1,"s":"ab\u0000z","long":"prefix89\u0000z"}`,
		`{"id":2,"s":"ab\u0000a","long":"prefix89\u0000a"}`,
		`{"id":3,"s":"ab\u0000a","long":"prefix89\u0000m"}`,
	}, "\n") + "\n"
	qGrpNul, _ := zj.Compile(`group_by(.s) | {k: .key, n: count}`)
	var out bytes.Buffer
	if err := qGrpNul.ExecuteBytes([]byte(nulRows), &out, zj.WithStrict(true)); err != nil {
		t.Fatal(err)
	}
	wantGrp := "{\"k\":\"ab\\u0000a\",\"n\":2}\n{\"k\":\"ab\\u0000z\",\"n\":1}\n"
	if out.String() != wantGrp {
		t.Fatalf("NUL group_by got %q, want %q", out.String(), wantGrp)
	}

	for _, sortKey := range []string{".s", ".long"} {
		qSortNul, _ := zj.Compile("sort_by(" + sortKey + ") | .id")
		out.Reset()
		if err := qSortNul.ExecuteBytes([]byte(nulRows), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "2\n3\n1\n" {
			t.Fatalf("NUL sort_by(%s) got %q, want 2\\n3\\n1\\n", sortKey, out.String())
		}
	}

	// 3. Clinger fast-path float boundaries, subnormals, MaxFloat64, 1e9999 / -1e9999, 1e-400:
	floatCases := []struct {
		lit  string
		want float64
	}{
		{"9007199254740991", 9007199254740991},
		{"9007199254740992", 9007199254740992},
		{"1e22", 1e22},
		{"1e-22", 1e-22},
		{"1e23", 1e23},
		{"5e-324", math.SmallestNonzeroFloat64},
		{"2.2250738585072014e-308", 2.2250738585072014e-308},
		{"1.7976931348623157e+308", math.MaxFloat64},
		{"-1.7976931348623157e+308", -math.MaxFloat64},
		{"1e9999", math.MaxFloat64},
		{"-1e9999", -math.MaxFloat64},
		{"1e-400", 0},
		{"-1e-400", 0},
	}
	for _, fc := range floatCases {
		doc := []byte(`{"x":` + fc.lit + `}`)
		got, ok := zj.GetFloat(doc, "x")
		if !ok || got != fc.want {
			t.Fatalf("GetFloat(%s) = %g (%v), want %g", fc.lit, got, ok, fc.want)
		}
	}
	// Exact int64 boundaries:
	if iv, ok := zj.GetInt([]byte(`{"i":9007199254740993}`), "i"); !ok || iv != 9007199254740993 {
		t.Fatalf("GetInt(2^53+1) = %d, %v", iv, ok)
	}
	if iv, ok := zj.GetInt([]byte(`{"i":9223372036854775807}`), "i"); !ok || iv != math.MaxInt64 {
		t.Fatalf("GetInt(MaxInt64) = %d, %v", iv, ok)
	}
	if iv, ok := zj.GetInt([]byte(`{"i":-9223372036854775808}`), "i"); !ok || iv != math.MinInt64 {
		t.Fatalf("GetInt(MinInt64) = %d, %v", iv, ok)
	}

	// Huge exponent sort_by and select(.x > 0) ordering: null < -1e9999 < -999 < 0 < 999 < 1e9999:
	hugeSortIn := []byte(strings.Join([]string{
		`{"id":"pos_huge","x":1e9999}`,
		`{"id":"pos","x":999}`,
		`{"id":"zero","x":0}`,
		`{"id":"neg","x":-999}`,
		`{"id":"neg_huge","x":-1e9999}`,
		`{"id":"null","x":null}`,
	}, "\n") + "\n")
	qHugeSort, _ := zj.Compile(`sort_by(.x) | .id`)
	out.Reset()
	if err := qHugeSort.ExecuteBytes(hugeSortIn, &out, zj.WithRawOutput(true), zj.WithStrict(true)); err != nil {
		t.Fatal(err)
	}
	if out.String() != "null\nneg_huge\nneg\nzero\npos\npos_huge\n" {
		t.Fatalf("huge exponent sort_by got:\n%s", out.String())
	}
	qHugePos, _ := zj.Compile(`select(.x > 0) | .id`)
	out.Reset()
	if err := qHugePos.ExecuteBytes(hugeSortIn, &out, zj.WithRawOutput(true)); err != nil {
		t.Fatal(err)
	}
	if out.String() != "pos_huge\npos\n" {
		t.Fatalf("huge exponent select(.x > 0) got %q", out.String())
	}

	// 4. UTF-8 BOM in zj.Get / GetString / GetInt / GetFloat + bare '\r' horizontal whitespace under --strict:
	bomDoc := []byte("\xEF\xBB\xBF{\"user\":{\"name\":\"linus\"},\"n\":77}")
	if s, ok := zj.GetString(bomDoc, "user", "name"); !ok || s != "linus" {
		t.Fatalf("GetString with UTF-8 BOM = %q, %v", s, ok)
	}
	if n, ok := zj.GetInt(bomDoc, "n"); !ok || n != 77 {
		t.Fatalf("GetInt with UTF-8 BOM = %d, %v", n, ok)
	}
	bareCR := []byte("\r{\"a\":1}\r{\"a\":2} \r \n\r{\"a\":3}\r\n")
	qA, _ := zj.Compile(`.a`)
	out.Reset()
	if err := qA.ExecuteBytes(bareCR, &out, zj.WithStrict(true)); err != nil {
		t.Fatalf("bare CR under --strict failed: %v", err)
	}
	if out.String() != "1\n2\n3\n" {
		t.Fatalf("bare CR got %q, want 1\\n2\\n3\\n", out.String())
	}

	// 5. Nesting depths 63, 64, 65 and 255, 256, 257 (both compact and multi-line pretty JSON in FormatAuto!):
	qIdent, _ := zj.Compile(`.`)
	for _, depth := range []int{63, 64, 65, 255, 256, 257} {
		compactDeep := []byte(strings.Repeat("[", depth) + "42" + strings.Repeat("]", depth) + "\n")
		if !zj.Validate(compactDeep) {
			t.Fatalf("Validate failed on compact depth %d", depth)
		}
		out.Reset()
		if err := qIdent.ExecuteBytes(compactDeep, &out, zj.WithStrict(true)); err != nil || out.Len() == 0 {
			t.Fatalf("compact depth %d failed: err=%v len=%d", depth, err, out.Len())
		}

		// Multi-line pretty array of depth `depth` (exercises probeMultiLineJSON in FormatAuto!):
		prettyDeep := []byte(strings.Repeat("[\n ", depth) + "42" + strings.Repeat("\n]", depth) + "\n")
		if !zj.Validate(prettyDeep) {
			t.Fatalf("Validate failed on pretty depth %d", depth)
		}
		out.Reset()
		if err := qIdent.ExecuteBytes(prettyDeep, &out, zj.WithStrict(true)); err != nil {
			t.Fatalf("pretty FormatAuto depth %d failed: %v", depth, err)
		}
		if strings.TrimSpace(out.String()) != strings.TrimSpace(string(compactDeep)) {
			t.Fatalf("pretty depth %d output mismatch", depth)
		}
	}
}

func TestBoundaryStraddleSweep(t *testing.T) {
	qTarget, err := zj.Compile(`[.s, .n, .ok]`)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Sweep byte offsets 0..135 across 8B SWAR, 64B SIMD, and 128B skipComposite thresholds:
	escapePayloads := []struct {
		rawEsc string
		want   string
	}{
		{`quote\"here`, "quote\"here"},
		{`back\\slash`, `back\slash`},
		{`combo\\\"end`, `combo\"end`},
		{`rocket\uD83D\uDE80go`, "rocket🚀go"},
	}

	for pad := 0; pad <= 135; pad++ {
		padStr := strings.Repeat("x", pad)
		for _, ep := range escapePayloads {
			doc := []byte(fmt.Sprintf(`{"pad":%q,"skip":{"arr":[1,2,{"k":%q}]},"s":"%s","n":-12345.675e+2,"ok":true}`+"\n",
				padStr, padStr, ep.rawEsc))
			if s, ok := zj.GetString(doc, "s"); !ok || s != ep.want {
				t.Fatalf("pad=%d GetString(s) = %q (%v), want %q", pad, s, ok, ep.want)
			}
			if f, ok := zj.GetFloat(doc, "n"); !ok || f != -1234567.5 {
				t.Fatalf("pad=%d GetFloat(n) = %v (%v)", pad, f, ok)
			}
			var out bytes.Buffer
			if err := qTarget.ExecuteBytes(doc, &out, zj.WithStrict(true)); err != nil {
				t.Fatalf("pad=%d ExecuteBytes failed: %v", pad, err)
			}
		}

		// Mismatched brackets [1,2} and {"a":1] at every offset 0..135 (both root and inside ignored sibling subtree!):
		badRoot1 := []byte(strings.Repeat(" ", pad) + `[1,2,` + fmt.Sprintf("%q", padStr) + `}`)
		badRoot2 := []byte(strings.Repeat(" ", pad) + `{"p":` + fmt.Sprintf("%q", padStr) + `]`)
		badSubtree := []byte(fmt.Sprintf(`{"bad":[1,%q},"ok":7}`, padStr))
		for _, bad := range [][]byte{badRoot1, badRoot2, badSubtree} {
			if zj.Validate(bad) {
				t.Fatalf("pad=%d Validate accepted mismatched brackets: %q", pad, bad)
			}
			if _, ok := zj.Get(bad, "ok"); ok {
				t.Fatalf("pad=%d Get(ok) accepted mismatched ignored subtree: %q", pad, bad)
			}
			if err := qTarget.ExecuteBytes(bad, io.Discard, zj.WithStrict(true)); !errors.Is(err, zj.ErrSyntax) {
				t.Fatalf("pad=%d strict ExecuteBytes accepted mismatched brackets: err=%v", pad, err)
			}
		}
	}

	// 2. ExecuteReaderAt straddles across 64 KiB ± 4 B and 1 MiB ± 4 B:
	for _, targetBoundary := range []int{64 << 10, 1 << 20} {
		for delta := -4; delta <= 4; delta++ {
			var buf bytes.Buffer
			seq := 0
			var wantSum int64
			for buf.Len() < targetBoundary+delta-96 {
				fmt.Fprintf(&buf, `{"seq":%d,"msg":"fill_record_0123456789abcdef"}`+"\n", seq)
				wantSum += int64(seq)
				seq++
			}
			// Place exact straddling record with \" and \uD83D\uDE80 crossing targetBoundary + delta:
			needPad := max(0, (targetBoundary+delta)-buf.Len()-24)
			fmt.Fprintf(&buf, "{\"seq\":%d,\"msg\":\"%s\\\"\\uD83D\\uDE80end\"}\r\n", seq, strings.Repeat("z", needPad))
			wantSum += int64(seq)
			seq++
			// Pad total file past targetBoundary + 160 KiB so ExecuteReaderAt runs full pread chunking:
			for range 2500 {
				fmt.Fprintf(&buf, `{"seq":%d,"msg":"tail_record_0123456789abcdef"}`+"\n", seq)
				wantSum += int64(seq)
				seq++
			}
			data := buf.Bytes()
			want := fmt.Sprintf("{\"n\":%d,\"s\":%d}\n", seq, wantSum)
			got := assertFourWayParity(t, fmt.Sprintf("straddle_%d_%+d", targetBoundary, delta), data, `{n: count, s: sum(.seq)}`, zj.WithStrict(true))
			if string(got) != want {
				t.Fatalf("boundary %d%+d got %q, want %q", targetBoundary, delta, string(got), want)
			}
		}
	}

	// 3. Single-line JSONL records of 80 KiB (> 64 KiB preadLookahead) and 1.15 MiB (> 1 MiB preadChunkSize):
	var giantBuf bytes.Buffer
	totalLen := 0
	writeGiantRec := func(id, blobLen int) {
		fmt.Fprintf(&giantBuf, `{"id":%d,"blob":"%s"}`+"\n", id, strings.Repeat("G", blobLen))
		totalLen += blobLen
	}
	for i := range 600 {
		writeGiantRec(i, 128)
	}
	writeGiantRec(10001, 80<<10) // 80 KiB single-line record (> 64 KiB lookahead!)
	for i := range 6000 {
		writeGiantRec(20000+i, 160)
	}
	writeGiantRec(90001, (1<<20)+160<<10) // ~1.15 MiB single-line record (> 1 MiB preadChunkSize!)
	for i := range 600 {
		writeGiantRec(30000+i, 128)
	}
	giantBytes := giantBuf.Bytes()

	gotGiant := assertFourWayParity(t, "giant_80KiB_and_1.15MiB_lines", giantBytes,
		`select(.id == 10001 or .id == 90001) | {id, len: (.blob | length)}`, zj.WithStrict(true))
	wantGiant := fmt.Sprintf("{\"id\":10001,\"len\":%d}\n{\"id\":90001,\"len\":%d}\n", 80<<10, (1<<20)+160<<10)
	if string(gotGiant) != wantGiant {
		t.Fatalf("giant single-line records got %q, want %q", string(gotGiant), wantGiant)
	}
	_ = strconv.Itoa(totalLen)
}
