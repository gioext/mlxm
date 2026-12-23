package runner

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// FindMLXLm locates the mlx_lm executable in PATH.
func FindMLXLm() (string, error) {
	path, err := exec.LookPath("mlx_lm")
	if err != nil {
		return "", errors.New("mlx_lm not found; run `mlxm install` to install mlx-lm")
	}
	return path, nil
}

// FindUV locates the uv executable in PATH.
func FindUV() (string, error) {
	path, err := exec.LookPath("uv")
	if err != nil {
		return "", errors.New("uv not found; install uv first (e.g. `mise use -g uv`)")
	}
	return path, nil
}

// FindHF locates the hf CLI, checking PATH first, then the mlx-lm tool environment.
func FindHF() (string, error) {
	if path, err := exec.LookPath("hf"); err == nil {
		return path, nil
	}

	if mlxPath, err := exec.LookPath("mlx_lm"); err == nil {
		if pyPath, err := shebangPython(mlxPath); err == nil {
			candidate := filepath.Join(filepath.Dir(pyPath), "hf")
			if isExecutable(candidate) {
				return candidate, nil
			}
		}
	}

	if uvPath, err := exec.LookPath("uv"); err == nil {
		out, err := exec.Command(uvPath, "tool", "dir").Output()
		if err == nil {
			toolDir := strings.TrimSpace(string(out))
			candidate := filepath.Join(toolDir, "mlx-lm", "bin", "hf")
			if isExecutable(candidate) {
				return candidate, nil
			}
		}
	}

	return "", errors.New("hf command not found; run `mlxm install` to install mlx-lm")
}

// MLXLmVersion returns the installed mlx-lm package version.
func MLXLmVersion() (string, error) {
	mlxPath, err := FindMLXLm()
	if err != nil {
		return "", err
	}

	if pyPath, err := shebangPython(mlxPath); err == nil {
		out, err := exec.Command(pyPath, "-c", "import importlib.metadata; print(importlib.metadata.version('mlx-lm'))").Output()
		if err == nil {
			v := strings.TrimSpace(string(out))
			if v != "" {
				return v, nil
			}
		}
	}

	return "", errors.New("failed to determine mlx-lm version")
}

// RunAttached runs a command attached directly to the current terminal's stdio.
func RunAttached(binPath string, args ...string) error {
	cmd := exec.Command(binPath, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func shebangPython(scriptPath string) (string, error) {
	f, err := os.Open(scriptPath)
	if err != nil {
		return "", err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	if !scanner.Scan() {
		return "", fmt.Errorf("empty script: %s", scriptPath)
	}
	line := strings.TrimSpace(scanner.Text())
	if !strings.HasPrefix(line, "#!") {
		return "", fmt.Errorf("no shebang in %s", scriptPath)
	}
	fields := strings.Fields(strings.TrimPrefix(line, "#!"))
	if len(fields) == 0 {
		return "", fmt.Errorf("invalid shebang in %s", scriptPath)
	}
	if filepath.Base(fields[0]) == "env" && len(fields) > 1 {
		return exec.LookPath(fields[1])
	}
	return fields[0], nil
}

func isExecutable(path string) bool {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		return false
	}
	return info.Mode()&0o111 != 0
}
