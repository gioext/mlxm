package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const (
	stateFileName = "server.json"
	logFileName   = "server.log"
	defaultHost   = "127.0.0.1"
	defaultPort   = "8080"
)

// State represents a running mlxm-managed server process.
type State struct {
	PID       int       `json:"pid"`
	Model     string    `json:"model"`
	Host      string    `json:"host"`
	Port      string    `json:"port"`
	LogPath   string    `json:"log_path,omitempty"`
	Daemon    bool      `json:"daemon"`
	StartedAt time.Time `json:"started_at"`
}

// StateDir resolves the directory where mlxm stores server state and logs.
func StateDir() (string, error) {
	if v := strings.TrimSpace(os.Getenv("MLXM_STATE_DIR")); v != "" {
		return v, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("failed to resolve home directory: %w", err)
	}
	return filepath.Join(home, ".cache", "mlxm"), nil
}

// Status returns the current server state if the recorded process is alive.
// If a stale state file exists for an exited process, it is removed automatically.
func Status(stateDir string) (*State, bool, error) {
	st, err := readState(stateDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, false, nil
		}
		return nil, false, err
	}

	if !isProcessAlive(st.PID) {
		_ = removeState(stateDir)
		return nil, false, nil
	}
	return st, true, nil
}

// StartForeground launches the server attached to the current terminal, recording its PID
// while running so `mlxm stop` can stop it from another terminal.
func StartForeground(stateDir, binPath, model string, extraArgs []string) error {
	if st, running, err := Status(stateDir); err != nil {
		return err
	} else if running {
		return fmt.Errorf("server is already running (PID: %d, model: %s, http://%s:%s); run `mlxm stop` first", st.PID, st.Model, st.Host, st.Port)
	}

	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		return fmt.Errorf("failed to create state directory: %w", err)
	}

	args := buildServerArgs(model, extraArgs)
	cmd := exec.Command(binPath, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to start server: %w", err)
	}

	host, port := parseHostPort(extraArgs)
	st := &State{
		PID:       cmd.Process.Pid,
		Model:     model,
		Host:      host,
		Port:      port,
		Daemon:    false,
		StartedAt: time.Now(),
	}
	if err := writeState(stateDir, st); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return err
	}
	defer removeState(stateDir)

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	waitCh := make(chan error, 1)
	go func() {
		waitCh <- cmd.Wait()
	}()

	select {
	case err := <-waitCh:
		return err
	case sig := <-sigCh:
		_ = cmd.Process.Signal(sig)
		err := <-waitCh
		// Graceful stop via Ctrl+C / SIGTERM should not report an error.
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return nil
		}
		return err
	}
}

// StartDaemon launches the server in the background, logging to <stateDir>/server.log.
func StartDaemon(stateDir, binPath, model string, extraArgs []string) (*State, error) {
	if st, running, err := Status(stateDir); err != nil {
		return nil, err
	} else if running {
		return nil, fmt.Errorf("server is already running (PID: %d, model: %s, http://%s:%s); run `mlxm stop` first", st.PID, st.Model, st.Host, st.Port)
	}

	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		return nil, fmt.Errorf("failed to create state directory: %w", err)
	}

	logPath := filepath.Join(stateDir, logFileName)
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return nil, fmt.Errorf("failed to open server log file: %w", err)
	}
	defer logFile.Close()

	args := buildServerArgs(model, extraArgs)
	cmd := exec.Command(binPath, args...)
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start server daemon: %w", err)
	}

	host, port := parseHostPort(extraArgs)
	st := &State{
		PID:       cmd.Process.Pid,
		Model:     model,
		Host:      host,
		Port:      port,
		LogPath:   logPath,
		Daemon:    true,
		StartedAt: time.Now(),
	}
	if err := writeState(stateDir, st); err != nil {
		_ = cmd.Process.Kill()
		return nil, err
	}

	_ = cmd.Process.Release()
	return st, nil
}

// Stop terminates the running server process and removes its state file.
func Stop(stateDir string) (*State, bool, error) {
	st, running, err := Status(stateDir)
	if err != nil {
		return nil, false, err
	}
	if !running {
		return nil, false, nil
	}

	if err := syscall.Kill(st.PID, syscall.SIGTERM); err != nil && !errors.Is(err, syscall.ESRCH) {
		return nil, false, fmt.Errorf("failed to send SIGTERM to PID %d: %w", st.PID, err)
	}

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if !isProcessAlive(st.PID) {
			_ = removeState(stateDir)
			return st, true, nil
		}
		time.Sleep(100 * time.Millisecond)
	}

	if err := syscall.Kill(st.PID, syscall.SIGKILL); err != nil && !errors.Is(err, syscall.ESRCH) {
		return nil, false, fmt.Errorf("failed to send SIGKILL to PID %d: %w", st.PID, err)
	}
	time.Sleep(100 * time.Millisecond)
	_ = removeState(stateDir)
	return st, true, nil
}

func buildServerArgs(model string, extraArgs []string) []string {
	args := make([]string, 0, 3+len(extraArgs))
	args = append(args, "server", "--model", model)
	args = append(args, extraArgs...)
	return args
}

func parseHostPort(args []string) (string, string) {
	host, port := defaultHost, defaultPort
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--host" && i+1 < len(args):
			host = args[i+1]
			i++
		case strings.HasPrefix(arg, "--host="):
			host = strings.TrimPrefix(arg, "--host=")
		case arg == "--port" && i+1 < len(args):
			port = args[i+1]
			i++
		case strings.HasPrefix(arg, "--port="):
			port = strings.TrimPrefix(arg, "--port=")
		}
	}
	return host, port
}

func readState(stateDir string) (*State, error) {
	data, err := os.ReadFile(filepath.Join(stateDir, stateFileName))
	if err != nil {
		return nil, err
	}
	var st State
	if err := json.Unmarshal(data, &st); err != nil {
		return nil, fmt.Errorf("failed to parse server state: %w", err)
	}
	return &st, nil
}

func writeState(stateDir string, st *State) error {
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal server state: %w", err)
	}
	return os.WriteFile(filepath.Join(stateDir, stateFileName), data, 0o644)
}

func removeState(stateDir string) error {
	err := os.Remove(filepath.Join(stateDir, stateFileName))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

func isProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
