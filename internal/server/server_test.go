package server_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDaemonLifecycle(t *testing.T) {
	stateDir := t.TempDir()
	binDir := t.TempDir()

	// Build the actual mlxm binary so serve -d runs in its own short-lived process
	// just like real CLI usage.
	mlxmBin := filepath.Join(binDir, "mlxm")
	buildCmd := exec.Command("go", "build", "-o", mlxmBin, "../..")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("failed to build mlxm: %v\n%s", err, string(out))
	}

	fakeMLXLm := filepath.Join(binDir, "mlx_lm")
	script := "#!/bin/sh\necho \"args:$*\"\nexec sleep 30\n"
	if err := os.WriteFile(fakeMLXLm, []byte(script), 0o755); err != nil {
		t.Fatalf("write fake mlx_lm: %v", err)
	}

	runMLXM := func(args ...string) (string, error) {
		cmd := exec.Command(mlxmBin, args...)
		cmd.Env = append(os.Environ(),
			"PATH="+binDir+string(os.PathListSeparator)+os.Getenv("PATH"),
			"MLXM_STATE_DIR="+stateDir,
		)
		out, err := cmd.CombinedOutput()
		return string(out), err
	}

	t.Cleanup(func() {
		_, _ = runMLXM("stop")
	})

	// Initially stopped
	out, err := runMLXM("status")
	if err != nil || !strings.Contains(out, "Server is stopped.") {
		t.Fatalf("expected stopped initially, out=%q err=%v", out, err)
	}

	// Start daemon with custom host/port
	out, err = runMLXM("serve", "org/test-model", "-d", "--host", "0.0.0.0", "--port=9090")
	if err != nil {
		t.Fatalf("serve -d failed: %v\n%s", err, out)
	}
	if !strings.Contains(out, "http://0.0.0.0:9090") {
		t.Fatalf("unexpected serve output: %q", out)
	}

	// Status reports running
	out, err = runMLXM("status")
	if err != nil || !strings.Contains(out, "Server is running.") || !strings.Contains(out, "org/test-model") {
		t.Fatalf("expected running status, out=%q err=%v", out, err)
	}

	// Second start must fail while already running
	if out, err := runMLXM("serve", "org/other-model", "-d"); err == nil {
		t.Fatalf("expected error when starting second daemon while one is running, out=%q", out)
	}

	// Wait briefly for the spawned process to write its startup log line
	logPath := filepath.Join(stateDir, "server.log")
	var logContent string
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if b, err := os.ReadFile(logPath); err == nil && strings.Contains(string(b), "args:") {
			logContent = string(b)
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !strings.Contains(logContent, "server --model org/test-model --max-tokens 4096 --host 0.0.0.0 --port=9090") {
		t.Fatalf("unexpected log content: %q", logContent)
	}

	// Stop terminates process and cleans up state
	out, err = runMLXM("stop")
	if err != nil || !strings.Contains(out, "Server stopped") {
		t.Fatalf("stop failed: out=%q err=%v", out, err)
	}

	// Status reports stopped and second Stop is idempotent
	out, err = runMLXM("status")
	if err != nil || !strings.Contains(out, "Server is stopped.") {
		t.Fatalf("expected stopped after stop, out=%q err=%v", out, err)
	}
	out, err = runMLXM("stop")
	if err != nil || !strings.Contains(out, "No running server.") {
		t.Fatalf("expected idempotent stop, out=%q err=%v", out, err)
	}
}
