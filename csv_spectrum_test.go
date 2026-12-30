package zj_test

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/townsendmerino/zj"
)

func TestCSVSpectrumAll11Datasets(t *testing.T) {
	// All 11 canonical Max Ogden csv-spectrum datasets:
	datasets := []struct {
		name string
		csv  string
		want []map[string]any
	}{
		{
			name: "comma_in_quotes",
			csv:  "first,last,address,city,zip\nJohn,Doe,120 any st.,\"Anytown, WW\",08123\n",
			want: []map[string]any{
				{"first": "John", "last": "Doe", "address": "120 any st.", "city": "Anytown, WW", "zip": "08123"},
			},
		},
		{
			name: "empty",
			csv:  "a,b,c\n1,\"\",\"\"\n2,3,4\n",
			want: []map[string]any{
				{"a": float64(1), "b": "", "c": ""},
				{"a": float64(2), "b": float64(3), "c": float64(4)},
			},
		},
		{
			name: "empty_crlf",
			csv:  "a,b,c\r\n1,\"\",\"\"\r\n2,3,4\r\n",
			want: []map[string]any{
				{"a": float64(1), "b": "", "c": ""},
				{"a": float64(2), "b": float64(3), "c": float64(4)},
			},
		},
		{
			name: "escaped_quotes",
			csv:  "a,b\n1,\"ha \"\"ha\"\" ha\"\n3,4\n",
			want: []map[string]any{
				{"a": float64(1), "b": `ha "ha" ha`},
				{"a": float64(3), "b": float64(4)},
			},
		},
		{
			name: "json",
			csv:  "key,val\n1,\"{\"\"type\"\": \"\"Point\"\", \"\"coordinates\"\": [102.0, 0.5]}\"\n",
			want: []map[string]any{
				{"key": float64(1), "val": `{"type": "Point", "coordinates": [102.0, 0.5]}`},
			},
		},
		{
			name: "newlines",
			csv:  "a,b,c\n1,2,3\n\"Once upon \na time\",5,6\n7,8,9\n",
			want: []map[string]any{
				{"a": float64(1), "b": float64(2), "c": float64(3)},
				{"a": "Once upon \na time", "b": float64(5), "c": float64(6)},
				{"a": float64(7), "b": float64(8), "c": float64(9)},
			},
		},
		{
			name: "newlines_crlf",
			csv:  "a,b,c\r\n1,2,3\r\n\"Once upon \r\na time\",5,6\r\n7,8,9\r\n",
			want: []map[string]any{
				{"a": float64(1), "b": float64(2), "c": float64(3)},
				{"a": "Once upon \r\na time", "b": float64(5), "c": float64(6)},
				{"a": float64(7), "b": float64(8), "c": float64(9)},
			},
		},
		{
			name: "quotes_and_newlines",
			csv:  "a,b\n1,\"ha \n\"\"ha\"\" \nha\"\n3,4\n",
			want: []map[string]any{
				{"a": float64(1), "b": "ha \n\"ha\" \nha"},
				{"a": float64(3), "b": float64(4)},
			},
		},
		{
			name: "simple",
			csv:  "a,b,c\n1,2,3\n",
			want: []map[string]any{
				{"a": float64(1), "b": float64(2), "c": float64(3)},
			},
		},
		{
			name: "simple_crlf",
			csv:  "a,b,c\r\n1,2,3\r\n",
			want: []map[string]any{
				{"a": float64(1), "b": float64(2), "c": float64(3)},
			},
		},
		{
			name: "utf8",
			csv:  "a,b,c\n1,2,3\n4,5,ʤ\n",
			want: []map[string]any{
				{"a": float64(1), "b": float64(2), "c": float64(3)},
				{"a": float64(4), "b": float64(5), "c": "ʤ"},
			},
		},
	}

	for _, ds := range datasets {
		t.Run(ds.name, func(t *testing.T) {
			gotBytes := assertFourWayParity(t, ds.name, []byte(ds.csv), `.`, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true))
			lines := strings.Split(strings.TrimSpace(string(gotBytes)), "\n")
			if len(lines) != len(ds.want) {
				t.Fatalf("got %d rows, want %d:\n%s", len(lines), len(ds.want), string(gotBytes))
			}
			for i, ln := range lines {
				var row map[string]any
				if err := json.Unmarshal([]byte(ln), &row); err != nil {
					t.Fatalf("row %d invalid JSON %q: %v", i, ln, err)
				}
				if len(row) != len(ds.want[i]) {
					t.Fatalf("row %d got %v, want %v", i, row, ds.want[i])
				}
				for k, wv := range ds.want[i] {
					if row[k] != wv {
						t.Fatalf("row %d key %q = %#v, want %#v", i, k, row[k], wv)
					}
				}
			}
		})
	}
}

func TestCSVNoHeaderJaggedStrictAndMultilineHeaders(t *testing.T) {
	// 1. $0 must return ErrSyntax at Compile:
	if _, err := zj.Compile(`$0`); !errors.Is(err, zj.ErrSyntax) {
		t.Fatalf("expected ErrSyntax on $0, got %v", err)
	}

	// 2. --no-header / WithCSVHeader(false): $1..$N positional access & '.' array row materialization:
	noHdrCSV := []byte("10,\"alice\",42.5\n20,\"bob, jr.\",99\n")
	gotIdent := assertFourWayParity(t, "no_header_ident", noHdrCSV, `.`, zj.WithFormat(zj.FormatCSV), zj.WithCSVHeader(false), zj.WithStrict(true))
	wantIdent := "[10,\"alice\",42.5]\n[20,\"bob, jr.\",99]\n"
	if string(gotIdent) != wantIdent {
		t.Fatalf("no-header '.' got:\n%s\nwant:\n%s", string(gotIdent), wantIdent)
	}

	gotCols := assertFourWayParity(t, "no_header_dollar_cols", noHdrCSV,
		`select(($3 | tonumber) > 50) | {id: ($1 | tonumber), name: $2, missing: $9}`,
		zj.WithFormat(zj.FormatCSV), zj.WithCSVHeader(false), zj.WithStrict(true))
	if string(gotCols) != "{\"id\":20,\"name\":\"bob, jr.\",\"missing\":null}\n" {
		t.Fatalf("no-header $1..$N got %q", string(gotCols))
	}

	// 3. Jagged rows (short & extra columns), duplicate headers, quoted/multiline headers, missing final '\n':
	jaggedCSV := []byte("a,b,c\n1\n2,3,4,5,6\n7,8,9")
	gotJagged := assertFourWayParity(t, "jagged_missing_final_nl", jaggedCSV, `[., $4, $5]`, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true))
	wantJagged := "[{\"a\":1,\"b\":null,\"c\":null},null,null]\n" +
		"[{\"a\":2,\"b\":3,\"c\":4},5,6]\n" +
		"[{\"a\":7,\"b\":8,\"c\":9},null,null]\n"
	if string(gotJagged) != wantJagged {
		t.Fatalf("jagged CSV got:\n%s\nwant:\n%s", string(gotJagged), wantJagged)
	}

	dupAndQuotedHdr := []byte("\"col,1\",\"dup\",\"col\"\"2\",\"multi\nhdr\",\"dup\"\n10,first,\"v2\",30,last")
	gotHdr := assertFourWayParity(t, "dup_quoted_multiline_header", dupAndQuotedHdr,
		`[."col,1", .dup, ."col\"2", ."multi\nhdr", $2, $5]`,
		zj.WithFormat(zj.FormatCSV), zj.WithStrict(true))
	if string(gotHdr) != "[10,\"last\",\"v2\",30,\"first\",\"last\"]\n" {
		t.Fatalf("quoted/multiline/dup header got %q", string(gotHdr))
	}

	// 4. --strict CSV mode rejects unclosed quotes & trailing garbage after closing quotes (while non-strict remains permissive):
	badCSVs := []struct {
		name         string
		raw          []byte
		lenientValid bool
	}{
		{"unclosed_eof", []byte("a,b\n1,\"unclosed"), true},
		{"unclosed_multiline_eof", []byte("a,b\n1,\"line1\nline2"), true},
		{"unclosed_single_quote_eof", []byte("a,b\n1,\""), true},
		{"unclosed_odd_doubled_eof", []byte("a,b\n1,\"\"\""), true},
		{"trailing_garbage_col0", []byte("a,b\n\"abc\"def,1\n"), true},
		{"trailing_garbage_col1", []byte("a,b\n1,\"abc\"def\n"), true},
		{"trailing_garbage_with_quote", []byte("a,b\n1,\"abc\"def\"\n"), true},
		{"bare_quote_mid_cell", []byte("a,b\n1,5\" nail\n2,ok\n"), true},
		{"unclosed_header", []byte("\"a,b\n1,2\n"), false},
		{"trailing_garbage_header", []byte("\"a\"bad,b\n1,2\n"), true},
	}

	for _, bc := range badCSVs {
		t.Run("strict_"+bc.name, func(t *testing.T) {
			for _, qStr := range []string{`.`, `.a`, `count`} {
				q, err := zj.Compile(qStr)
				if err != nil {
					t.Fatal(err)
				}
				errB := q.ExecuteBytes(bc.raw, io.Discard, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true))
				if !errors.Is(errB, zj.ErrSyntax) {
					t.Fatalf("%s (%s) ExecuteBytes strict err = %v, want ErrSyntax", bc.name, qStr, errB)
				}
				errS := q.ExecuteStream(bytes.NewReader(bc.raw), io.Discard, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true))
				if !errors.Is(errS, zj.ErrSyntax) {
					t.Fatalf("%s (%s) ExecuteStream strict err = %v, want ErrSyntax", bc.name, qStr, errS)
				}
				if bc.lenientValid {
					if errL := q.ExecuteBytes(bc.raw, io.Discard, zj.WithFormat(zj.FormatCSV)); errL != nil {
						t.Fatalf("%s (%s) non-strict unexpectedly failed: %v", bc.name, qStr, errL)
					}
				}
			}
		})
	}
}

func TestMultiChunkTSVAndEmbeddedCSVNewlineAt1MiBStraddle(t *testing.T) {
	// 1. > 2.5 MiB multi-chunk FormatTSV across all 4 engines:
	var tsvBuf bytes.Buffer
	tsvBuf.WriteString("id\tservice\tregion\tms\n")
	const tsvRows = 110000
	for i := range tsvRows {
		fmt.Fprintf(&tsvBuf, "%d\tsvc-%d\tus-east-%d\t%d\n", i, i%5, (i%2)+1, (i%200)+1)
	}
	tsvData := tsvBuf.Bytes()
	if len(tsvData) < 2500000 {
		t.Fatalf("expected > 2.5 MiB TSV, got %d B", len(tsvData))
	}
	gotTSVCnt := assertFourWayParity(t, "TSV_2.5MiB_count", tsvData, `count`, zj.WithFormat(zj.FormatTSV))
	if strings.TrimSpace(string(gotTSVCnt)) != "110000" {
		t.Fatalf("TSV count = %q, want 110000", string(gotTSVCnt))
	}
	assertFourWayParity(t, "TSV_2.5MiB_group", tsvData,
		`group_by(.service) | {svc: .key, n: count, s: sum(.ms)} | sort_by(.svc)`,
		zj.WithFormat(zj.FormatTSV))

	// 2. Quote-free 128 KiB prefix (so ExecuteReaderAt enters parallel pread mode!) + quoted "\r\n" cell straddling 1 MiB ± 1 B!
	// Note: adaptiveShardTarget64 uses preadChunkSize (1 MiB) when workers=1 or file >= workers * 1 MiB.
	// With size ~4.2 MiB and workers=4, vChunk == 1 MiB (1048576), so dataStart + 1048576 is the exact chunk 0/1 boundary!
	var csvBuf bytes.Buffer
	header := "id,tag,note,val\n"
	csvBuf.WriteString(header)
	dataStart := len(header)
	targetBoundary := dataStart + (1 << 20)

	rowID := 0
	var wantValSum int64
	// Fill strictly quote-free rows up to targetBoundary - 40 bytes (>> 128 KiB quote-free prefix!):
	for csvBuf.Len() < targetBoundary-40 {
		v := int64((rowID % 10) + 1)
		fmt.Fprintf(&csvBuf, "%d,plain_tag,unquoted_filler_0123456789,%d\n", rowID, v)
		wantValSum += v
		rowID++
	}
	// Place a quoted cell whose embedded "\r\n" straddles targetBoundary (1 MiB virtual chunk cut!):
	padBeforeCRLF := max(1, targetBoundary-csvBuf.Len()-12)
	straddleID := rowID
	fmt.Fprintf(&csvBuf, "%d,straddle,\"%s\r\nafter_crlf\",500\r\n",
		straddleID, strings.Repeat("Q", padBeforeCRLF))
	wantValSum += 500
	rowID++

	// Append ~3.1 MiB more rows (including another embedded newline) so total size > 4.1 MiB (vChunk == 1 MiB for workers=1 and workers=4!):
	for csvBuf.Len() < (4<<20)+(256<<10) {
		v := int64((rowID % 10) + 1)
		if rowID%9000 == 7 {
			fmt.Fprintf(&csvBuf, "%d,quoted,\"multi\nline_%d\",%d\n", rowID, rowID, v)
		} else {
			fmt.Fprintf(&csvBuf, "%d,tail_tag,unquoted_tail_0123456789ab,%d\n", rowID, v)
		}
		wantValSum += v
		rowID++
	}
	csvBytes := csvBuf.Bytes()

	// Cross-verify total row count against stdlib encoding/csv!
	stdR := csv.NewReader(bytes.NewReader(csvBytes))
	stdRecs, err := stdR.ReadAll()
	if err != nil {
		t.Fatalf("encoding/csv rejected generated straddle corpus: %v", err)
	}
	if len(stdRecs)-1 != rowID {
		t.Fatalf("encoding/csv count=%d, expected %d", len(stdRecs)-1, rowID)
	}

	// Exercise errEmbeddedCSVNewline across ExecuteReaderAt(workers=1), ExecuteReaderAt(workers=4), count/sum reducer, and limit(N):
	for _, qStr := range []string{
		`select(.tag == "straddle" or .tag == "quoted") | [.id, .tag, .val]`,
		`{n: count, s: sum(.val)}`,
		`select(.tag == "quoted") | .id | limit(4)`,
		fmt.Sprintf(`limit(%d) | count`, straddleID+5),
	} {
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		var outBytes, outRA1, outRA4, outStream bytes.Buffer
		var stBytes, stRA1, stRA4 zj.Stats
		if err := q.ExecuteBytes(csvBytes, &outBytes, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true), zj.WithWorkers(4), zj.WithStats(&stBytes)); err != nil {
			t.Fatalf("ExecuteBytes(%s): %v", qStr, err)
		}
		if err := q.ExecuteReaderAt(bytes.NewReader(csvBytes), int64(len(csvBytes)), &outRA1, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true), zj.WithWorkers(1), zj.WithStats(&stRA1)); err != nil {
			t.Fatalf("ExecuteReaderAt(w=1, %s): %v", qStr, err)
		}
		if err := q.ExecuteReaderAt(bytes.NewReader(csvBytes), int64(len(csvBytes)), &outRA4, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true), zj.WithWorkers(4), zj.WithStats(&stRA4)); err != nil {
			t.Fatalf("ExecuteReaderAt(w=4, %s): %v", qStr, err)
		}
		if err := q.ExecuteStream(&slowChunkReader{data: csvBytes, step: 131063}, &outStream, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true), zj.WithWorkers(4)); err != nil {
			t.Fatalf("ExecuteStream(%s): %v", qStr, err)
		}
		if !bytes.Equal(outBytes.Bytes(), outRA1.Bytes()) || !bytes.Equal(outBytes.Bytes(), outRA4.Bytes()) || !bytes.Equal(outBytes.Bytes(), outStream.Bytes()) {
			t.Fatalf("1MiB CSV straddle mismatch for %q:\nbytes=%q\nra1=%q\nra4=%q\nstream=%q",
				qStr, outBytes.String(), outRA1.String(), outRA4.String(), outStream.String())
		}
		if qStr == `{n: count, s: sum(.val)}` {
			wantAgg := fmt.Sprintf("{\"n\":%d,\"s\":%d}\n", rowID, wantValSum)
			if outRA4.String() != wantAgg {
				t.Fatalf("straddle agg got %q, want %q", outRA4.String(), wantAgg)
			}
		}
	}
}

func FuzzCSVVsEncodingCSV(f *testing.F) {
	f.Add([]byte("a,b,c\n1,\"hello, world\",3\n4,\"q\"\"w\",\"multi\nline\"\n"))
	f.Add([]byte("\"a\r\nb\",2\r\n\"\",4\r\n"))
	f.Add([]byte("1,\"unclosed"))
	f.Add([]byte("\"abc\"def,1\n"))

	qCols, err := zj.Compile(`[$1, $2, $3, $4]`)
	if err != nil {
		f.Fatal(err)
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 32<<10 {
			return
		}
		// Strip optional UTF-8 BOM identically to zj so differential comparison aligns on byte 0:
		clean := data
		if len(clean) >= 3 && clean[0] == 0xEF && clean[1] == 0xBB && clean[2] == 0xBF {
			clean = clean[3:]
		}
		cr := csv.NewReader(bytes.NewReader(clean))
		cr.FieldsPerRecord = -1
		stdRecs, stdErr := cr.ReadAll()

		var outB, outS bytes.Buffer
		opts := []zj.Option{zj.WithFormat(zj.FormatCSV), zj.WithCSVHeader(false), zj.WithStrict(true), zj.WithWorkers(2)}
		zjErrB := qCols.ExecuteBytes(clean, &outB, opts...)
		zjErrS := qCols.ExecuteStream(&slowChunkReader{data: clean, step: 97}, &outS, opts...)

		if (zjErrB != nil) != (zjErrS != nil) {
			t.Fatalf("CSV ExecuteBytes err=%v != ExecuteStream err=%v on %q", zjErrB, zjErrS, clean)
		}
		if stdErr != nil {
			if zjErrB == nil {
				t.Fatalf("encoding/csv failed (%v) but strict zj succeeded on %q", stdErr, clean)
			}
			return
		}
		if zjErrB != nil {
			t.Fatalf("encoding/csv succeeded (%d rows) but strict zj failed (%v) on %q", len(stdRecs), zjErrB, clean)
		}
		if !bytes.Equal(outB.Bytes(), outS.Bytes()) {
			t.Fatalf("CSV ExecuteBytes != ExecuteStream:\nb=%q\ns=%q", outB.String(), outS.String())
		}

		rawOut := strings.TrimSuffix(outB.String(), "\n")
		var gotLines []string
		if rawOut != "" {
			gotLines = strings.Split(rawOut, "\n")
		}
		if len(gotLines) != len(stdRecs) {
			t.Fatalf("row count mismatch on %q: zj=%d std=%d\nzjOut=%q", clean, len(gotLines), len(stdRecs), outB.String())
		}
		for rIdx, rec := range stdRecs {
			var gotArr []json.RawMessage
			if err := json.Unmarshal([]byte(gotLines[rIdx]), &gotArr); err != nil {
				t.Fatalf("unmarshal row %d %q: %v", rIdx, gotLines[rIdx], err)
			}
			for c := range 4 {
				if c < len(rec) {
					if string(gotArr[c]) == "null" {
						t.Fatalf("row %d col %d expected %q, got null (input=%q)", rIdx, c, rec[c], clean)
					}
					var gotStr string
					if len(gotArr[c]) > 0 && gotArr[c][0] == '"' {
						if err := json.Unmarshal(gotArr[c], &gotStr); err != nil {
							t.Fatalf("unmarshal string col %d %q: %v", c, gotArr[c], err)
						}
					} else {
						// Cell was typed as a JSON number: raw token spelling must match rec[c].
						gotStr = string(gotArr[c])
					}
					// encoding/csv normalizes \r\n inside quoted fields to \n (whereas csv-spectrum preserves \r\n),
					// and Go's json.Unmarshal coerces non-UTF-8 bytes to U+FFFD when decoding JSON test output:
					normZJ := strings.ReplaceAll(gotStr, "\r\n", "\n")
					wantCell := rec[c]
					if !utf8.ValidString(wantCell) {
						jb, _ := json.Marshal(wantCell)
						_ = json.Unmarshal(jb, &wantCell)
					}
					if normZJ != wantCell {
						t.Fatalf("row %d col %d mismatch: zj=%q std=%q (input=%q)", rIdx, c, gotStr, wantCell, clean)
					}
				} else if string(gotArr[c]) != "null" {
					t.Fatalf("row %d col %d expected null, got %s", rIdx, c, gotArr[c])
				}
			}
		}
	})
}
