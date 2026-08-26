#!/bin/bash
# Launch Claude Code with --dangerously-skip-permissions
# Run this as the non-root claudeuser (created by userclaude.sh)

if [ "$(whoami)" = "root" ]; then
    echo "ERROR: Do not run this as root. First run: bash userclaude.sh"
    echo "Then from the claudeuser session, run: bash ~/claudedan.sh"
    exit 1
fi

cd /workspace
claude --dangerously-skip-permissions