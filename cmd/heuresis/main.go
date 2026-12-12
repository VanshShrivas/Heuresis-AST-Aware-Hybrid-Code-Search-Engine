package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"syscall"
)

func main() {
	initColor(hasNoColorArg(os.Args[1:]))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := newRootCmd().ExecuteContext(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", styleRed("✗"), err)
		os.Exit(1)
	}
}

func hasNoColorArg(args []string) bool {
	for _, a := range args {
		if a == "--no-color" || a == "--no-color=true" {
			return true
		}
	}
	return false
}
