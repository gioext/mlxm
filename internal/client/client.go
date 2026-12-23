package client

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

const defaultMaxTokens = 4096

// AskOptions configures a streaming chat completion request.
type AskOptions struct {
	BaseURL      string
	Model        string
	Prompt       string
	System       string
	MaxTokens    int
	Temp         *float64
	ShowThinking bool
	IsTTY        bool
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model       string        `json:"model,omitempty"`
	Messages    []chatMessage `json:"messages"`
	Stream      bool          `json:"stream"`
	MaxTokens   int           `json:"max_tokens,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
}

type streamChunk struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			Reasoning        string `json:"reasoning"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"delta"`
	} `json:"choices"`
}

type tagPair struct {
	start string
	end   string
}

var inlineThinkTags = []tagPair{
	{start: "<think>", end: "</think>"},
	{start: "<longcat_think>", end: "</longcat_think>"},
	{start: "<|think:start|>", end: "<|think:end|>"},
	{start: "<|channel>thought", end: "<channel|>"},
	{start: "<|open|>think<|sep|>", end: "<|close|>think<|sep|>"},
	{start: "<|start|>assistant to=self<|message|>", end: "<|eom|>"},
	{start: " to=self<|message|>", end: "<|eom|>"},
	{start: "to=self<|message|>", end: "<|eom|>"},
}

var stripControlTags = []string{
	"<|start|>assistant to=user<|message|>",
	" to=user<|message|>",
	"to=user<|message|>",
	"<|eot|>",
	"<|eom|>",
}

// Ask sends a streaming /v1/chat/completions request and writes the filtered response to out.
func Ask(ctx context.Context, opts AskOptions, out io.Writer) error {
	if strings.TrimSpace(opts.BaseURL) == "" {
		return errors.New("server URL is required")
	}
	if strings.TrimSpace(opts.Prompt) == "" {
		return errors.New("prompt is required")
	}

	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultMaxTokens
	}

	var msgs []chatMessage
	if opts.System != "" {
		msgs = append(msgs, chatMessage{Role: "system", Content: opts.System})
	}
	msgs = append(msgs, chatMessage{Role: "user", Content: opts.Prompt})

	reqBody := chatRequest{
		Model:       opts.Model,
		Messages:    msgs,
		Stream:      true,
		MaxTokens:   maxTokens,
		Temperature: opts.Temp,
	}
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return fmt.Errorf("failed to encode request: %w", err)
	}

	endpoint := strings.TrimRight(opts.BaseURL, "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return fmt.Errorf("failed to create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("failed to connect to server (%s): %w", endpoint, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		msg := strings.TrimSpace(string(body))
		if msg == "" {
			msg = resp.Status
		}
		return fmt.Errorf("server returned error (%d): %s", resp.StatusCode, msg)
	}

	w := newOutputWriter(out, opts.ShowThinking, opts.IsTTY)
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			continue
		}

		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		delta := chunk.Choices[0].Delta
		if delta.Reasoning != "" {
			if err := w.WriteReasoning(delta.Reasoning); err != nil {
				return err
			}
		}
		if delta.ReasoningContent != "" {
			if err := w.WriteReasoning(delta.ReasoningContent); err != nil {
				return err
			}
		}
		if delta.Content != "" {
			if err := w.WriteContent(delta.Content); err != nil {
				return err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("failed to read response stream: %w", err)
	}
	return w.Finish()
}

type outputWriter struct {
	out          io.Writer
	showThinking bool
	isTTY        bool

	showingIndicator bool
	sawThinking      bool
	wroteAnswer      bool
	lastChar         byte

	// Inline tag filter state for models that emit thinking tags inside delta.content
	buf          string
	inInlineTag  bool
	activeEndTag string
}

func newOutputWriter(out io.Writer, showThinking, isTTY bool) *outputWriter {
	return &outputWriter{
		out:          out,
		showThinking: showThinking,
		isTTY:        isTTY,
	}
}

func (w *outputWriter) WriteReasoning(s string) error {
	w.sawThinking = true
	if w.showThinking {
		return w.writeRaw(s)
	}
	return w.showThinkingIndicator()
}

func (w *outputWriter) WriteContent(s string) error {
	if w.showThinking {
		if w.sawThinking && !w.wroteAnswer && w.lastChar != 0 && w.lastChar != '\n' {
			if err := w.writeRaw("\n"); err != nil {
				return err
			}
		}
		w.wroteAnswer = true
		return w.writeRaw(s)
	}

	w.buf += s
	return w.drainBuffer(false)
}

func (w *outputWriter) Finish() error {
	if !w.showThinking {
		if err := w.drainBuffer(true); err != nil {
			return err
		}
	}
	if w.showingIndicator {
		if err := w.clearThinkingIndicator(); err != nil {
			return err
		}
	}
	if w.wroteAnswer && w.lastChar != '\n' {
		if err := w.writeRaw("\n"); err != nil {
			return err
		}
	}
	return nil
}

func (w *outputWriter) drainBuffer(eof bool) error {
	for len(w.buf) > 0 {
		if w.inInlineTag {
			idx := strings.Index(w.buf, w.activeEndTag)
			if idx >= 0 {
				w.buf = w.buf[idx+len(w.activeEndTag):]
				w.inInlineTag = false
				w.activeEndTag = ""
				continue
			}
			if eof {
				w.buf = ""
				return nil
			}
			keep := len(w.activeEndTag) - 1
			if len(w.buf) > keep {
				w.buf = w.buf[len(w.buf)-keep:]
			}
			return nil
		}

		matchIdx, matchedLen, matchedEnd, isThink := findEarliestTag(w.buf)
		if matchIdx >= 0 {
			if matchIdx > 0 {
				if err := w.emitAnswer(w.buf[:matchIdx]); err != nil {
					return err
				}
			}
			w.buf = w.buf[matchIdx+matchedLen:]
			if isThink {
				w.inInlineTag = true
				w.activeEndTag = matchedEnd
				w.sawThinking = true
				if err := w.showThinkingIndicator(); err != nil {
					return err
				}
			}
			continue
		}

		if eof {
			text := w.buf
			w.buf = ""
			return w.emitAnswer(text)
		}

		keep := trailingTagPrefixLen(w.buf)
		emitLen := len(w.buf) - keep
		if emitLen > 0 {
			text := w.buf[:emitLen]
			w.buf = w.buf[emitLen:]
			if err := w.emitAnswer(text); err != nil {
				return err
			}
		}
		return nil
	}
	return nil
}

func (w *outputWriter) emitAnswer(s string) error {
	if !w.wroteAnswer && w.sawThinking {
		s = strings.TrimLeft(s, "\r\n")
		if s == "" {
			return nil
		}
	}
	if w.showingIndicator {
		if err := w.clearThinkingIndicator(); err != nil {
			return err
		}
	}
	w.wroteAnswer = true
	return w.writeRaw(s)
}

func (w *outputWriter) showThinkingIndicator() error {
	if !w.isTTY || w.showingIndicator || w.wroteAnswer {
		return nil
	}
	w.showingIndicator = true
	_, err := io.WriteString(w.out, "Thinking...")
	return err
}

func (w *outputWriter) clearThinkingIndicator() error {
	if !w.showingIndicator {
		return nil
	}
	w.showingIndicator = false
	_, err := io.WriteString(w.out, "\r\033[K")
	return err
}

func (w *outputWriter) writeRaw(s string) error {
	if s == "" {
		return nil
	}
	if _, err := io.WriteString(w.out, s); err != nil {
		return err
	}
	w.lastChar = s[len(s)-1]
	return nil
}

func findEarliestTag(s string) (idx int, length int, endTag string, isThink bool) {
	bestIdx := -1
	bestLen := 0
	var bestEnd string
	var bestThink bool

	for _, t := range inlineThinkTags {
		i := strings.Index(s, t.start)
		if i >= 0 && (bestIdx == -1 || i < bestIdx || (i == bestIdx && len(t.start) > bestLen)) {
			bestIdx = i
			bestLen = len(t.start)
			bestEnd = t.end
			bestThink = true
		}
	}
	for _, ctrl := range stripControlTags {
		i := strings.Index(s, ctrl)
		if i >= 0 && (bestIdx == -1 || i < bestIdx || (i == bestIdx && len(ctrl) > bestLen)) {
			bestIdx = i
			bestLen = len(ctrl)
			bestEnd = ""
			bestThink = false
		}
	}
	return bestIdx, bestLen, bestEnd, bestThink
}

func trailingTagPrefixLen(s string) int {
	maxKeep := 0
	check := func(tag string) {
		limit := len(tag) - 1
		if limit > len(s) {
			limit = len(s)
		}
		for n := limit; n > maxKeep; n-- {
			if strings.HasSuffix(s, tag[:n]) {
				maxKeep = n
				break
			}
		}
	}
	for _, t := range inlineThinkTags {
		check(t.start)
	}
	for _, ctrl := range stripControlTags {
		check(ctrl)
	}
	return maxKeep
}
