package client_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"mlxm/internal/client"
)

func sseServer(t *testing.T, chunks []string, checkReq func(map[string]any)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if checkReq != nil {
			checkReq(body)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		for _, c := range chunks {
			fmt.Fprintf(w, "data: %s\n\n", c)
			if flusher != nil {
				flusher.Flush()
			}
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
}

func TestAskFiltersReasoningField(t *testing.T) {
	chunks := []string{
		`{"choices":[{"delta":{"reasoning":"step 1..."}}]}`,
		`{"choices":[{"delta":{"reasoning":"step 2..."}}]}`,
		`{"choices":[{"delta":{"content":"\n"}}]}`,
		`{"choices":[{"delta":{"content":"回答"}}]}`,
		`{"choices":[{"delta":{"content":"です。"}}]}`,
	}

	var gotMaxTokens float64
	srv := sseServer(t, chunks, func(req map[string]any) {
		gotMaxTokens, _ = req["max_tokens"].(float64)
	})
	defer srv.Close()

	// Non-TTY: only answer text, no Thinking... noise
	var buf bytes.Buffer
	err := client.Ask(context.Background(), client.AskOptions{
		BaseURL: srv.URL,
		Model:   "org/model",
		Prompt:  "hello",
		IsTTY:   false,
	}, &buf)
	if err != nil {
		t.Fatalf("Ask failed: %v", err)
	}
	if gotMaxTokens != 4096 {
		t.Fatalf("expected default max_tokens 4096, got %v", gotMaxTokens)
	}
	if buf.String() != "回答です。\n" {
		t.Fatalf("unexpected non-TTY output: %q", buf.String())
	}

	// TTY: shows Thinking..., clears it, then prints answer
	buf.Reset()
	err = client.Ask(context.Background(), client.AskOptions{
		BaseURL: srv.URL,
		Model:   "org/model",
		Prompt:  "hello",
		IsTTY:   true,
	}, &buf)
	if err != nil {
		t.Fatalf("Ask TTY failed: %v", err)
	}
	if buf.String() != "Thinking...\r\033[K回答です。\n" {
		t.Fatalf("unexpected TTY output: %q", buf.String())
	}

	// ShowThinking: includes reasoning and answer
	buf.Reset()
	err = client.Ask(context.Background(), client.AskOptions{
		BaseURL:      srv.URL,
		Model:        "org/model",
		Prompt:       "hello",
		ShowThinking: true,
	}, &buf)
	if err != nil {
		t.Fatalf("Ask ShowThinking failed: %v", err)
	}
	if !strings.Contains(buf.String(), "step 1...step 2...") || !strings.Contains(buf.String(), "回答です。") {
		t.Fatalf("expected both reasoning and answer, got %q", buf.String())
	}
}

func TestAskFiltersInlineThinkTagsAcrossChunks(t *testing.T) {
	chunks := []string{
		`{"choices":[{"delta":{"content":"<thi"}}]}`,
		`{"choices":[{"delta":{"content":"nk>secret thought</th"}}]}`,
		`{"choices":[{"delta":{"content":"ink>\n最終回答"}}]}`,
	}

	srv := sseServer(t, chunks, nil)
	defer srv.Close()

	var buf bytes.Buffer
	err := client.Ask(context.Background(), client.AskOptions{
		BaseURL: srv.URL,
		Prompt:  "hi",
		IsTTY:   true,
	}, &buf)
	if err != nil {
		t.Fatalf("Ask failed: %v", err)
	}
	if buf.String() != "Thinking...\r\033[K最終回答\n" {
		t.Fatalf("unexpected output: %q", buf.String())
	}
}

func TestAskFiltersMuseGlimmerFormat(t *testing.T) {
	chunks := []string{
		`{"choices":[{"delta":{"content":" to=self"}}]}`,
		`{"choices":[{"delta":{"content":"<|message|>private reasoning here"}}]}`,
		`{"choices":[{"delta":{"content":"<|eom|><|start|>assistant to=user"}}]}`,
		`{"choices":[{"delta":{"content":"<|message|>こんにちは！<|eot|>"}}]}`,
	}

	srv := sseServer(t, chunks, nil)
	defer srv.Close()

	var buf bytes.Buffer
	err := client.Ask(context.Background(), client.AskOptions{
		BaseURL: srv.URL,
		Prompt:  "hi",
		IsTTY:   true,
	}, &buf)
	if err != nil {
		t.Fatalf("Ask failed: %v", err)
	}
	if buf.String() != "Thinking...\r\033[Kこんにちは！\n" {
		t.Fatalf("unexpected output: %q", buf.String())
	}
}

func TestAskServerError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "model not loaded", http.StatusInternalServerError)
	}))
	defer srv.Close()

	var buf bytes.Buffer
	err := client.Ask(context.Background(), client.AskOptions{
		BaseURL: srv.URL,
		Prompt:  "hi",
	}, &buf)
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("expected 500 error, got %v", err)
	}
}
