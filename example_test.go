package zj_test

import (
	"bytes"
	"fmt"
	"strings"

	"github.com/townsendmerino/zj"
)

func ExampleGetString() {
	doc := []byte(`{"service":"checkout","status":503,"tags":["edge","us-west","canary"]}`)

	svc, _ := zj.GetString(doc, "service")
	status, _ := zj.GetInt(doc, "status")
	lastTag, _ := zj.GetString(doc, "tags", "-1")
	fmt.Printf("%s %d %s\n", svc, status, lastTag)
	// Output:
	// checkout 503 canary
}

func ExampleCompile() {
	logs := strings.Join([]string{
		`{"route":"/api/pay","status":503,"ms":180}`,
		`{"route":"/api/pay","status":502,"ms":120}`,
		`{"route":"/api/health","status":200,"ms":2}`,
		`{"route":"/api/auth","status":500,"ms":60}`,
	}, "\n") + "\n"

	q, err := zj.Compile(`select(.status >= 500) | group_by(.route) | {route: .key, errors: count, avg_ms: avg(.ms)} | sort_by(.route)`)
	if err != nil {
		panic(err)
	}

	var out bytes.Buffer
	if err := q.ExecuteBytes([]byte(logs), &out, zj.WithWorkers(2)); err != nil {
		panic(err)
	}
	fmt.Print(out.String())
	// Output:
	// {"route":"/api/auth","errors":1,"avg_ms":60}
	// {"route":"/api/pay","errors":2,"avg_ms":150}
}
