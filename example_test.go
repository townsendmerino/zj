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

func ExampleQuery_NewSession() {
	q, err := zj.Compile(`group_by(.env) | {env: .key, n: count, sum_ms: sum(.ms)} | sort_by(.env)`)
	if err != nil {
		panic(err)
	}

	var out bytes.Buffer
	sess := q.NewSession(&out, zj.WithWorkers(2))
	if err := sess.ExecuteBytes([]byte("{\"env\":\"prod\",\"ms\":12}\n{\"env\":\"stage\",\"ms\":5}\n")); err != nil {
		panic(err)
	}
	if err := sess.ExecuteStream(strings.NewReader("env,ms\nprod,18\n"), zj.WithFormat(zj.FormatCSV)); err != nil {
		panic(err)
	}
	if err := sess.Finish(); err != nil {
		panic(err)
	}
	fmt.Print(out.String())
	// Output:
	// {"env":"prod","n":2,"sum_ms":30}
	// {"env":"stage","n":1,"sum_ms":5}
}
