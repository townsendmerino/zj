package zj_test

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/townsendmerino/zj"
)

type jqOracleCase struct {
	name      string
	input     string
	query     string
	jqQuery   string // optional jq-syntax equivalent for zj convenience shorthands like {.user.name}
	rawOut    bool
	nullInput bool
	prettyOut bool
	needJQ17  bool
}

func runLiveJQ(jqPath string, tc jqOracleCase) ([]byte, error) {
	var args []string
	if !tc.prettyOut {
		args = append(args, "-c")
	}
	if tc.rawOut {
		args = append(args, "-r")
	}
	if tc.nullInput {
		args = append(args, "-n")
	}
	qStr := tc.query
	if tc.jqQuery != "" {
		qStr = tc.jqQuery
	}
	args = append(args, "--", qStr)

	cmd := exec.Command(jqPath, args...)
	if !tc.nullInput {
		cmd.Stdin = strings.NewReader(tc.input)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("jq %v failed: %v (%s)", args, err, strings.TrimSpace(stderr.String()))
	}
	return bytes.ReplaceAll(stdout.Bytes(), []byte("\r\n"), []byte("\n")), nil
}

func TestDifferentialAgainstLiveJQ(t *testing.T) {
	jqPath, err := exec.LookPath("jq")
	if err != nil {
		t.Skip("jq not found in PATH; skipping live differential oracle")
	}
	verOut, _ := exec.Command(jqPath, "--version").CombinedOutput()
	verStr := string(verOut)
	isJQ17Plus := !strings.Contains(verStr, "jq-1.5") && !strings.Contains(verStr, "jq-1.6")
	// jq 1.7 had a transient regression where unary minus on zero (-0, -(0), 0 | -.) emitted "-0";
	// jq 1.8+ restored "0" while preserving "-0" for IEEE-754 multiplication (0 * -1) and tonumber.
	isJQ17Only := strings.Contains(verStr, "jq-1.7")

	const (
		docRich = `{"id":42,"a":10,"b":3,"neg":-7.5,"zero":0,"empty":"","flag":true,"no":false,"nil":null,"str":"hello world","esc":"line1\nline2\t\"q\"\\end","utf8":"café 🚀","weird.key":"dotted!","and":"kw_and","or":"kw_or","user":{"name":"ada","role":"eng"},"arr":[10,20,30,40],"nested":{"groups":[{"tag":"x","vals":[1,2]},{"tag":"y","vals":[3,4,5]}]},"obj":{"k2":2,"k1":1}}` + "\n"

		docJSONL = `{"id":1,"env":"prod","ms":120,"ok":true,"note":"fast","tags":["a","b"],"meta":{"x":1}}` + "\n" +
			`{"id":2,"env":"stage","ms":45,"ok":false,"note":null,"tags":[],"meta":{"x":2}}` + "\n" +
			`{"id":3,"env":"prod","ms":510,"ok":true,"note":"tab\there\nline","tags":["c"],"meta":{"x":3}}` + "\n" +
			`{"id":4,"env":"dev","ms":0,"ok":false,"note":"","tags":["d","e","f"],"meta":{}}` + "\n"

		docPretty = "{\n  \"user\": {\n    \"name\": \"grace\",\n    \"scores\": [\n      10,\n      25,\n      40\n    ]\n  },\n  \"active\": true,\n  \"meta\": {\n    \"b\": 2,\n    \"a\": 1\n  }\n}\n"

		docLongArr = `[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24]` + "\n"

		docDupKeys = `{"b":1,"a":2,"c":9,"a":3,"b":4}` + "\n"

		docTSVCSV = `{"arr":[1,null,true,false,"","plain","a,b","q\"w","t\tn\rr\\b"],"a":"hello, \"world\"","b":"tab\there","c":99,"d":null}` + "\n"
	)

	var cases []jqOracleCase
	add := func(c jqOracleCase) { cases = append(cases, c) }

	// 1. Arithmetic, .-1, postfix .field-1, [idx]-1, and unary minus (38 cases)
	arithExprs := []string{
		`1 + 2`, `10 - 3`, `6 * 7`, `15 / 2`, `1 + 2 * 3`, `(1 + 2) * 3`,
		`10 - 3 - 2`, `20 / 4 / 2`, `-1`, `--5`, `---5`, `-0`, `-(0)`, `0 * -1`,
		`-2 * 3`, `2 * -3`, `10 / -2`, `-10 + 3`, `1 - -2`, `-(1 + 2)`,
		`5 | .-1`, `5 | . - 1`, `5 | .- 1`, `5 | . -1`, `5 | -.`, `0 | -.`,
		`{a:10}.a-1`, `({a:10}).a - 1`, `-{a:10}.a`, `[10,20,30][1]-5`, `([10,20])[0] - 3`,
		`"foo" + "bar"`, `"" + "abc"`, `"abc" + ""`,
		`[1,2] + [3,4]`, `[] + [1]`, `{"a":1,"b":2} + {"b":3,"c":4}`, `{"b":1,"a":2} + {"a":20,"c":3}`,
		`null + 5`, `5 + null`, `null + "hi"`, `"hi" + null`, `null + [1]`, `null + {"a":1}`, `null + null`,
		`1e308 * 10`, `-1e308 * 10`,
	}
	for i, q := range arithExprs {
		add(jqOracleCase{name: fmt.Sprintf("arith_null_%02d", i), query: q, nullInput: true})
	}
	docArithQueries := []string{
		`.a + .b`, `.a - .b`, `.a * .b`, `.a / 4`, `.a-1`, `.a - 1`, `-.a`, `-.neg`, `-.zero`,
		`-(.a + .b)`, `-(.a - .b) * 2`, `.str + "!"`, `.esc + "\nmore"`,
		`.missing + 7`, `7 + .missing`, `.missing + .nil`,
	}
	for i, q := range docArithQueries {
		add(jqOracleCase{name: fmt.Sprintf("arith_doc_%02d", i), input: docRich, query: q})
	}

	// 2. Alternative operator // falsy matrix (20 cases)
	altQueries := []string{
		`0 // 99`, `"" // "fallback"`, `[] // [1]`, `{} // {"a":1}`,
		`false // "fallback"`, `null // "fallback"`,
		`false // false`, `null // false`, `false // null`, `null // null`,
		`null // false // 0 // "unreachable"`, `false // null // "" // "unreachable"`,
		`false // null // [] // "unreachable"`, `false // null // {} // "unreachable"`,
	}
	for i, q := range altQueries {
		add(jqOracleCase{name: fmt.Sprintf("alt_null_%02d", i), query: q, nullInput: true})
	}
	docAltQueries := []string{
		`.zero // 99`, `.empty // "fb"`, `.flag // "fb"`, `.no // "fb"`, `.nil // "fb"`, `.missing // "fb"`,
		`.missing // .no // .nil // .zero`, `.missing // .no // false`, `.no // .missing`,
	}
	for i, q := range docAltQueries {
		add(jqOracleCase{name: fmt.Sprintf("alt_doc_%02d", i), input: docRich, query: q})
	}

	// 3. Value-context & select(...) and / or / not + keyword field names (24 cases)
	logicNullQueries := []string{
		`true and true`, `true and false`, `false and true`, `false and false`,
		`null and true`, `true and null`, `0 and "x"`, `"" and []`, `{} and 0`,
		`true or false`, `false or true`, `false or false`, `null or false`, `false or null`,
		`0 or false`, `"" or null`, `[] or false`, `{} or null`,
		`[true, false, null, 0, "", [], {}] | .[0] | not`,
		`false | not`, `null | not`, `0 | not`, `"" | not`, `[] | not`, `{} | not`,
		`true and (false | not)`, `(null or false) | not`,
	}
	for i, q := range logicNullQueries {
		add(jqOracleCase{name: fmt.Sprintf("logic_null_%02d", i), query: q, nullInput: true})
	}
	add(jqOracleCase{name: "logic_not1_false", query: `not(false)`, jqQuery: `false | not`, nullInput: true})
	add(jqOracleCase{name: "logic_not1_zero", query: `not(0)`, jqQuery: `0 | not`, nullInput: true})
	logicDocQueries := []string{
		`select(.ok and .ms >= 100) | .id`,
		`select(.ok or .ms == 0) | .id`,
		`select(.ok | not) | .id`,
		`select((.env == "prod" and .ms > 200) or (.env == "dev" and (.ok | not))) | .id`,
		`[(.ok and (.ms > 50)), (.ok or (.ms == 0)), (.note | not)]`,
	}
	for i, q := range logicDocQueries {
		add(jqOracleCase{name: fmt.Sprintf("logic_jsonl_%02d", i), input: docJSONL, query: q})
	}
	add(jqOracleCase{name: "kw_and_or_fields", input: docRich, query: `[.and, .or, (.flag and (.no | not))]`})

	// 4. Comparisons ==, !=, <, <=, >, >=: cross-type, >2^53 ints, escapes, arrays, objects (46 cases)
	cmpQueries := []struct {
		q    string
		jq17 bool
	}{
		{`null == null`, false}, {`null != false`, false}, {`false < true`, false}, {`true > false`, false},
		{`null < false`, false}, {`false < -999999`, false}, {`true < -999999`, false},
		{`999999 < ""`, false}, {`"z" < []`, false}, {`[999] < {}`, false},
		{`1 == 1.0`, false}, {`1 == 1e0`, false}, {`-0 == 0`, false}, {`-0.0 == 0.0`, false},
		{`9007199254740993 == 9007199254740992`, true},
		{`9007199254740993 != 9007199254740992`, true},
		{`9007199254740991 < 9007199254740992`, false},
		{`-9007199254740992 < -9007199254740991`, false},
		{`9007199254740992 > 9007199254740991`, false},
		{`"a\nb" == "a\u000ab"`, false}, {`"\u00e9" == "é"`, false}, {`"\uD83D\uDE80" == "🚀"`, false},
		{`"abc" < "abd"`, false}, {`"abc" <= "abc"`, false}, {`"abd" >= "abc"`, false},
		// Structural array equality & lexicographical ordering:
		{`[] == []`, false}, {`[1] == [1.0]`, false}, {`[1, "a", true] == [1.0, "a", true]`, false},
		{`[1, 2] != [2, 1]`, false}, {`[2] < [10]`, false}, {`[10] > [2]`, false},
		{`[1, 2] > [1]`, false}, {`[1] < [1, -999]`, false}, {`[1, 2] <= [1, 2.0]`, false},
		{`[[1], [2]] < [[1], [10]]`, false},
		// Structural object equality & jq jv_cmp key-first ordering:
		{`{} == {}`, false}, {`{"a":1,"b":2} == {"b":2,"a":1}`, false},
		{`{"a":1,"b":[1.0,{"x":2,"y":3}]} == {"b":[1,{"y":3.0,"x":2}],"a":1.0}`, false},
		{`{"a":1,"a":2} == {"a":2}`, false}, {`{"a":1,"b":2} != {"a":1,"b":3}`, false},
		{`{} < {"a":1}`, false}, {`{"a":99} < {"b":1}`, false}, {`{"b":1} > {"a":99}`, false},
		{`{"a":99} < {"a":1,"b":0}`, false}, {`{"a":1,"b":1} < {"a":1,"b":2}`, false},
		{`{"a":1,"b":9} < {"a":2,"b":0}`, false}, {`{"a":1,"b":2} >= {"b":2,"a":1}`, false},
	}
	for i, cq := range cmpQueries {
		add(jqOracleCase{name: fmt.Sprintf("cmp_%02d", i), query: cq.q, nullInput: true, needJQ17: cq.jq17})
	}

	// 5. Iterators .[], chained .a[].b[], negative indices (-1 and < -16 two-pass!), weird keys, object constructors (36 cases)
	pathAndIterQueries := []struct {
		in  string
		q   string
		raw bool
	}{
		{docRich, `.arr[]`, false},
		{docRich, `.obj | .[]`, false},
		{docDupKeys, `.[]`, false},
		{docRich, `.nested.groups[].vals[]`, false},
		{docRich, `.nested.groups[].tag`, true},
		{`{"a":[{"b":[{"c":1},{"c":2}]},{"b":[{"c":3}]}]}` + "\n", `.a[].b[].c`, false},
		{`[[1,2],[3,[4,5]]]` + "\n", `.[][]`, false},
		{docRich, `.arr[0]`, false},
		{docRich, `.arr[-1]`, false},
		{docRich, `.arr[-4]`, false},
		{docRich, `.arr[-5]`, false},
		{docRich, `.arr[99]`, false},
		{docRich, `.arr[ -1 ]`, false},
		{docLongArr, `.[-1]`, false},
		{docLongArr, `.[-16]`, false},
		{docLongArr, `.[-17]`, false},
		{docLongArr, `.[-20]`, false},
		{docLongArr, `.[-25]`, false},
		{docLongArr, `.[-26]`, false},
		{docLongArr, `[.[-1], .[-16], .[-17], .[-20], .[-25], .[-30]]`, false},
		{docRich, `."weird.key"`, true},
		{docRich, `.["weird.key"]`, true},
		{docRich, `.user["name"]`, true},
		{docRich, `{id, user}`, false},
		{docRich, `{id, flag, "w.k": ."weird.key", next: (.a + 1)}`, false},
		{`[{"x":10},{"x":20},{"x":30}]`, `.[] | select(.x >= 20) | .x`, false},
	}
	for i, pq := range pathAndIterQueries {
		add(jqOracleCase{name: fmt.Sprintf("path_iter_%02d", i), input: pq.in, query: pq.q, rawOut: pq.raw})
	}
	add(jqOracleCase{name: "shorthand_nested_user_name", input: docRich, query: `{.user.name}`, jqQuery: `{name: .user.name}`})
	add(jqOracleCase{
		name:    "shorthand_pretty_nested",
		input:   docPretty,
		query:   `{.user.name, first: .user.scores[0], last: .user.scores[-1]}`,
		jqQuery: `{name: .user.name, first: .user.scores[0], last: .user.scores[-1]}`,
	})

	// 6. Builtins: type, length, keys, has, contains, startswith, endswith, tonumber, tostring (48 cases)
	builtinCases := []struct {
		in   string
		q    string
		raw  bool
		null bool
	}{
		// type
		{"", `[null, false, true, 0, -3.5, "", "hi", [], [1], {}, {"a":1}] | .[] | type`, false, true},
		{"", `[null, false, 42, "s", [1], {"a":1}] | .[] | type`, true, true},
		{docRich, `[(.nil | type), (.flag | type), (.a | type), (.str | type), (.arr | type), (.user | type), (.missing | type)]`, false, false},
		// length
		{"", `null | length`, false, true},
		{"", `"" | length`, false, true},
		{"", `"hello" | length`, false, true},
		{docRich, `.utf8 | length`, false, false},
		{docRich, `.esc | length`, false, false},
		{docRich, `.arr | length`, false, false},
		{docRich, `.obj | length`, false, false},
		{docDupKeys, `length`, false, false},
		{"", `0 | length`, false, true},
		{"", `-42.25 | length`, false, true},
		{"", `12.5 | length`, false, true},
		{docRich, `[(.nil | length), (.utf8 | length), (.arr | length), (.neg | length)]`, false, false},
		// keys
		{docRich, `.obj | keys`, false, false},
		{docRich, `.arr | keys`, false, false},
		{docDupKeys, `keys`, false, false},
		{`{"z":1,"\u0061":2,"m":3,"a":4}` + "\n", `keys`, false, false},
		{`[]` + "\n", `keys`, false, false},
		{`{}` + "\n", `keys`, false, false},
		// has
		{docRich, `[has("id"), has("nil"), has("missing"), (.user | has("name"))]`, false, false},
		{docRich, `.arr | [has(0), has(3), has(4), has(-1)]`, false, false},
		// contains
		{"", `"foobar" | [contains("bar"), contains("foo"), contains(""), contains("baz")]`, false, true},
		{docRich, `.esc | [contains("\nline2"), contains("\"q\""), contains("nope")]`, false, false},
		{"", `[1,2,3] | [contains([2]), contains([3,1]), contains([]), contains([4])]`, false, true},
		{"", `["foobar","foobaz"] | [contains(["baz","bar"]), contains(["qux"])]`, false, true},
		{"", `{"a":1,"b":{"x":10,"y":20}} | [contains({"a":1}), contains({"b":{"y":20}}), contains({"b":{"y":99}})]`, false, true},
		// startswith / endswith
		{docRich, `.str | [startswith("hello"), startswith(""), startswith("world"), endswith("world"), endswith(""), endswith("hello")]`, false, false},
		{docRich, `.utf8 | [startswith("café"), endswith("🚀")]`, false, false},
		// tonumber
		{"", `["42", "-17.5", "1000", "0", "-0"] | .[] | tonumber`, false, true},
		{"", `42 | tonumber`, false, true},
		{`{"s":"123.45","n":99}` + "\n", `[(.s | tonumber), (.n | tonumber)]`, false, false},
		// tostring
		{"", `[null, true, false, 0, -42, 3.5, "already", [1,2], {"a":1}] | .[] | tostring`, false, true},
		{"", `[null, true, 123, "raw_str", [1,"x"]] | .[] | tostring`, true, true},
		{docRich, `[(.a | tostring), (.flag | tostring), (.nil | tostring), (.str | tostring)]`, false, false},
	}
	for i, bc := range builtinCases {
		add(jqOracleCase{name: fmt.Sprintf("builtin_%02d", i), input: bc.in, query: bc.q, rawOut: bc.raw, nullInput: bc.null})
	}
	// Verify zj 1-arg builtin forms match jq pipe forms byte-for-byte:
	add(jqOracleCase{
		name:    "builtin_call1_forms",
		input:   docRich,
		query:   `[type(.a), length(.utf8), tonumber("99"), tostring(.flag)]`,
		jqQuery: `[(.a | type), (.utf8 | length), ("99" | tonumber), (.flag | tostring)]`,
	})

	// 7. Fused & unfused @tsv and @csv in BOTH -r (-rc) and -c modes + pretty JSON output (24 cases)
	fmtQueries := []string{
		`[.a, .b, .c, .d] | @tsv`,
		`[.a, .b, .c, .d] | @csv`,
		`.arr | @tsv`,
		`.arr | @csv`,
	}
	for i, fq := range fmtQueries {
		add(jqOracleCase{name: fmt.Sprintf("fmt_raw_%02d", i), input: docTSVCSV, query: fq, rawOut: true})
		add(jqOracleCase{name: fmt.Sprintf("fmt_compact_%02d", i), input: docTSVCSV, query: fq, rawOut: false})
	}
	jsonlFmtQueries := []string{
		`select(.ms > 0) | [.id, .env, .ms, .ok, .note] | @tsv`,
		`select(.ms >= 0) | [.id, .env, .ms, .ok, .note] | @csv`,
		`.tags | @tsv`,
		`.tags | @csv`,
	}
	for i, fq := range jsonlFmtQueries {
		add(jqOracleCase{name: fmt.Sprintf("fmt_jsonl_raw_%02d", i), input: docJSONL, query: fq, rawOut: true})
		add(jqOracleCase{name: fmt.Sprintf("fmt_jsonl_compact_%02d", i), input: docJSONL, query: fq, rawOut: false})
	}
	prettyCases := []string{
		`.`,
		`{user: .user.name, scores: .user.scores, active}`,
		`.meta`,
	}
	for i, pq := range prettyCases {
		add(jqOracleCase{name: fmt.Sprintf("pretty_out_%02d", i), input: docPretty, query: pq, prettyOut: true})
	}

	if len(cases) < 200 {
		t.Fatalf("expected >= 200 differential jq oracle cases, got %d", len(cases))
	}
	t.Logf("running %d differential queries against live %s (%s)", len(cases), jqPath, strings.TrimSpace(string(verOut)))

	type result struct {
		idx int
		err error
	}
	workCh := make(chan int, len(cases))
	for i := range cases {
		workCh <- i
	}
	close(workCh)

	resCh := make(chan result, len(cases))
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range workCh {
				tc := cases[idx]
				if tc.needJQ17 && !isJQ17Plus {
					continue
				}
				want, jerr := runLiveJQ(jqPath, tc)
				if jerr != nil {
					resCh <- result{idx: idx, err: fmt.Errorf("[%s] %w", tc.name, jerr)}
					continue
				}
				if isJQ17Only && bytes.Equal(want, []byte("-0\n")) &&
					(tc.query == "-0" || tc.query == "-(0)" || tc.query == "0 | -." || tc.query == "-.zero") {
					want = []byte("0\n")
				}
				q, cerr := zj.Compile(tc.query)
				if cerr != nil {
					resCh <- result{idx: idx, err: fmt.Errorf("[%s] Compile(%q): %w", tc.name, tc.query, cerr)}
					continue
				}
				opts := []zj.Option{
					zj.WithRawOutput(tc.rawOut),
					zj.WithCompact(!tc.prettyOut),
					zj.WithNullInput(tc.nullInput),
					zj.WithWorkers(2),
				}
				var got bytes.Buffer
				if eerr := q.ExecuteBytes([]byte(tc.input), &got, opts...); eerr != nil {
					resCh <- result{idx: idx, err: fmt.Errorf("[%s] ExecuteBytes(%q): %w", tc.name, tc.query, eerr)}
					continue
				}
				if !bytes.Equal(got.Bytes(), want) {
					resCh <- result{
						idx: idx,
						err: fmt.Errorf("[%s] query=%q (raw=%v null=%v pretty=%v)\n zj: %q\n jq: %q",
							tc.name, tc.query, tc.rawOut, tc.nullInput, tc.prettyOut, got.String(), string(want)),
					}
				}
			}
		}()
	}
	wg.Wait()
	close(resCh)

	for r := range resCh {
		if r.err != nil {
			t.Error(r.err)
		}
	}

	// Verify exact > 2^53 64-bit integer relational ordering (where C jq truncates < / > to IEEE-754 double):
	for _, exactExpr := range []struct {
		q    string
		want string
	}{
		{`9007199254740993 == 9007199254740992`, "false\n"},
		{`9007199254740993 > 9007199254740992`, "true\n"},
		{`-9007199254740993 < -9007199254740992`, "true\n"},
		{`9223372036854775807 > 9223372036854775806`, "true\n"},
	} {
		q, err := zj.Compile(exactExpr.q)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := q.ExecuteBytes(nil, &out, zj.WithNullInput(true)); err != nil || out.String() != exactExpr.want {
			t.Fatalf("exact int64 %q = %q (%v), want %q", exactExpr.q, out.String(), err, exactExpr.want)
		}
	}
}

func assertFourWayParity(t *testing.T, label string, data []byte, queryStr string, baseOpts ...zj.Option) []byte {
	t.Helper()
	q, err := zj.Compile(queryStr)
	if err != nil {
		t.Fatalf("%s Compile(%q): %v", label, queryStr, err)
	}

	opts1 := append(append([]zj.Option{}, baseOpts...), zj.WithWorkers(1))
	opts4 := append(append([]zj.Option{}, baseOpts...), zj.WithWorkers(4))

	var outB1, outB4, outRA, outSt bytes.Buffer
	if err := q.ExecuteBytes(data, &outB1, opts1...); err != nil {
		t.Fatalf("%s ExecuteBytes(w=1) %q: %v", label, queryStr, err)
	}
	if err := q.ExecuteBytes(data, &outB4, opts4...); err != nil {
		t.Fatalf("%s ExecuteBytes(w=4) %q: %v", label, queryStr, err)
	}
	if err := q.ExecuteReaderAt(bytes.NewReader(data), int64(len(data)), &outRA, opts4...); err != nil {
		t.Fatalf("%s ExecuteReaderAt(w=4) %q: %v", label, queryStr, err)
	}
	cr := &slowChunkReader{data: data, step: 65521} // prime chunk size straddling 64 KiB & 1 MiB boundaries
	if err := q.ExecuteStream(cr, &outSt, opts4...); err != nil {
		t.Fatalf("%s ExecuteStream(w=4) %q: %v", label, queryStr, err)
	}

	want := outB1.Bytes()
	if !bytes.Equal(outB4.Bytes(), want) {
		t.Fatalf("%s %q ExecuteBytes(w=4) != ExecuteBytes(w=1):\nw4=%q\nw1=%q", label, queryStr, outB4.String(), outB1.String())
	}
	if !bytes.Equal(outRA.Bytes(), want) {
		t.Fatalf("%s %q ExecuteReaderAt(w=4) != ExecuteBytes(w=1):\nra=%q\nw1=%q", label, queryStr, outRA.String(), outB1.String())
	}
	if !bytes.Equal(outSt.Bytes(), want) {
		t.Fatalf("%s %q ExecuteStream(w=4) != ExecuteBytes(w=1):\nst=%q\nw1=%q", label, queryStr, outSt.String(), outB1.String())
	}
	return want
}

func TestEngineFourWayParity(t *testing.T) {
	// Build > 2.4 MiB JSONL dataset so all 4 engines exercise true multi-shard parallel paths (never < 64 KiB / < 2 MiB shortcuts).
	var jsonlBuf bytes.Buffer
	envs := []string{"prod", "stage", "dev"}
	routes := []string{"/pay", "/auth", "/cart", "/orders"}
	const nRows = 18000
	for i := range nRows {
		fmt.Fprintf(&jsonlBuf,
			`{"seq":%d,"env":%q,"route":%q,"ms":%d,"neg":%d,"note":"item_%d\t\"ok\"","items":[{"v":%d},{"v":%d}],"pad":"%s"}`+"\n",
			i, envs[i%len(envs)], routes[i%len(routes)], (i%250)+1, -(i % 50), i%17, i%7, (i+1)%7, strings.Repeat("p", 32))
	}
	jsonlData := jsonlBuf.Bytes()

	for _, qStr := range []string{
		`select(.env == "prod" and .ms >= 200) | {seq, route, delta: (.ms - 1), inv: (-.ms)}`,
		`select(.seq < 50) | .items[].v`,
		`select(.ms >= 245) | [.seq, .route, .note] | @tsv`,
		`select(.ms >= 245) | [.seq, .route, .note] | @csv`,
		`count`,
		`{n: count, s: sum(.ms), mn: min(.neg), mx: max(.ms), p50: p50(.ms), p99: p99(.ms)}`,
		`group_by(.route) | {route: .key, n: count, s: sum(.ms), p95: p95(.ms)} | sort_by(.route)`,
		`select(.ms >= 240) | {seq, ms} | sort_by(.ms)`,
		`select(.ms >= 240) | {seq, ms} | rsort_by(.ms)`,
		`select(.ms >= 245) | .seq | reverse`,
		`select(.env == "stage") | .seq | limit(15)`,
		`limit(0)`,
	} {
		assertFourWayParity(t, "JSONL", jsonlData, qStr, zj.WithRawOutput(strings.Contains(qStr, "@tsv")))
	}

	// Quoted CSV > 2.3 MiB across all 4 engines:
	var csvBuf bytes.Buffer
	csvBuf.WriteString("seq,route,note,ms\n")
	for i := range 28000 {
		fmt.Fprintf(&csvBuf, "%d,%q,\"note, \"\"%d\"\" padding_for_shard_size_test\",%d\n",
			i, routes[i%len(routes)], i%23, (i%100)+1)
	}
	csvData := csvBuf.Bytes()
	for _, qStr := range []string{
		`select(.ms >= 98) | {seq: ($1 | tonumber), route, note}`,
		`group_by(.route) | {route: .key, n: count, s: sum(.ms)}`,
		`select(.ms == 100) | .seq | reverse`,
		`select(.ms >= 90) | [$1, .route, .ms] | @tsv`,
		`limit(7) | .route`,
	} {
		assertFourWayParity(t, "CSV", csvData, qStr, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true))
	}
}

func TestEmptyInputReducers(t *testing.T) {
	emptyInputs := []struct {
		name string
		data []byte
		opts []zj.Option
	}{
		{"nil_bytes", nil, nil},
		{"zero_bytes", []byte{}, nil},
		{"whitespace_only", []byte("   \t\r\n  \n"), nil},
		{"utf8_bom_only", []byte("\xEF\xBB\xBF"), nil},
		{"csv_header_only", []byte("id,route,ms\n"), []zj.Option{zj.WithFormat(zj.FormatCSV)}},
		{"tsv_header_only", []byte("id\troute\tms\r\n"), []zj.Option{zj.WithFormat(zj.FormatTSV)}},
	}

	reducerExpect := []struct {
		query string
		want  string
	}{
		{`count`, "0\n"},
		{`sum(.ms)`, "0\n"},
		{`avg(.ms)`, "null\n"},
		{`min(.ms)`, "null\n"},
		{`max(.ms)`, "null\n"},
		{`p50(.ms)`, "null\n"},
		{`p99(.ms)`, "null\n"},
		{`{n: count, s: sum(.ms), a: avg(.ms), mn: min(.ms), mx: max(.ms), q: p99(.ms)}`, "{\"n\":0,\"s\":0,\"a\":null,\"mn\":null,\"mx\":null,\"q\":null}\n"},
		{`group_by(.route)`, ""},
		{`group_by(.route) | {route: .key, n: count}`, ""},
		{`sort_by(.ms)`, ""},
		{`rsort_by(.ms)`, ""},
		{`reverse`, ""},
		{`limit(0)`, ""},
		{`limit(10)`, ""},
		{`.`, ""},
	}

	for _, in := range emptyInputs {
		for _, rc := range reducerExpect {
			got := assertFourWayParity(t, in.name, in.data, rc.query, in.opts...)
			if string(got) != rc.want {
				t.Fatalf("%s query %q got %q, want %q", in.name, rc.query, string(got), rc.want)
			}
		}
	}

	// Non-empty input with limit(0) must also emit 0 bytes across all 4 engines:
	nonEmpty := []byte(`{"ms":10}` + "\n" + `{"ms":20}` + "\n")
	if got := assertFourWayParity(t, "non_empty_limit0", nonEmpty, `limit(0)`); len(got) != 0 {
		t.Fatalf("limit(0) on non-empty input emitted %q, want empty", string(got))
	}
}

var fuzzSeedQueries = []string{
	`.`,
	`.a`,
	`-.a`,
	`.a - 1`,
	`select(.a > 0) | {a, b}`,
	`select((.a // 0) >= 0) | [.a, .b] | @tsv`,
	`[.a, .b] | @csv`,
	`.items[].x`,
	`keys`,
	`length`,
	`type`,
	`count`,
	`sum(.a)`,
	`min(.a)`,
	`max(.a)`,
	`group_by(.b) | {k: .key, n: count, s: sum(.a)}`,
	`sort_by(.a)`,
	`rsort_by(.b)`,
	`reverse`,
	`limit(3)`,
}

func FuzzDifferentialEngines(f *testing.F) {
	f.Add([]byte(`{"a":1,"b":"x","items":[{"x":10},{"x":20}]}`+"\n"+`{"a":-2,"b":"y","items":[]}`+"\n"), uint8(0), uint16(17), false)
	f.Add([]byte("{\n  \"a\": 1e9999,\n  \"b\": \"esc\\\"quote\\n\"\n}\n"), uint8(4), uint16(7), true)
	f.Add([]byte("a,b\n10,\"hello, \"\"world\"\"\"\n20,\"multi\nline\"\n"), uint8(15), uint16(31), true)
	f.Add([]byte("\xEF\xBB\xBF[{\"a\":3,\"b\":\"z\"},{\"a\":1,\"b\":\"a\"}]\n"), uint8(16), uint16(64), false)

	f.Fuzz(func(t *testing.T, data []byte, qIdx uint8, stepRaw uint16, strict bool) {
		if len(data) > 64<<10 {
			return
		}
		qStr := fuzzSeedQueries[int(qIdx)%len(fuzzSeedQueries)]
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatalf("Compile(%q): %v", qStr, err)
		}
		step := int(stepRaw%4096) + 1
		base := []zj.Option{zj.WithStrict(strict), zj.WithMaxMemory(4 << 20)}

		var out1, out4, outRA, outSt bytes.Buffer
		err1 := q.ExecuteBytes(data, &out1, append(append([]zj.Option{}, base...), zj.WithWorkers(1))...)
		err4 := q.ExecuteBytes(data, &out4, append(append([]zj.Option{}, base...), zj.WithWorkers(4))...)
		errRA := q.ExecuteReaderAt(bytes.NewReader(data), int64(len(data)), &outRA, append(append([]zj.Option{}, base...), zj.WithWorkers(2))...)
		errSt := q.ExecuteStream(&slowChunkReader{data: data, step: step}, &outSt, append(append([]zj.Option{}, base...), zj.WithWorkers(2))...)

		if (err1 != nil) != (err4 != nil) || (err1 != nil) != (errRA != nil) || (err1 != nil) != (errSt != nil) {
			// Ignore ErrLimitExceeded boundary variations; syntax parity must always match!
			if errors.Is(err1, zj.ErrLimitExceeded) || errors.Is(err4, zj.ErrLimitExceeded) ||
				errors.Is(errRA, zj.ErrLimitExceeded) || errors.Is(errSt, zj.ErrLimitExceeded) {
				return
			}
			t.Fatalf("error mismatch for %q (strict=%v): b1=%v b4=%v ra=%v st=%v", qStr, strict, err1, err4, errRA, errSt)
		}
		if err1 != nil {
			return
		}
		if !bytes.Equal(out1.Bytes(), out4.Bytes()) {
			t.Fatalf("b1 != b4 for %q:\nb1=%q\nb4=%q", qStr, out1.String(), out4.String())
		}
		if !bytes.Equal(out1.Bytes(), outRA.Bytes()) {
			t.Fatalf("b1 != ra for %q:\nb1=%q\nra=%q", qStr, out1.String(), outRA.String())
		}
		if !bytes.Equal(out1.Bytes(), outSt.Bytes()) {
			t.Fatalf("b1 != stream(step=%d) for %q:\nb1=%q\nst=%q", step, qStr, out1.String(), outSt.String())
		}
	})
}

var _ = io.Discard
var _ = strconv.Itoa
