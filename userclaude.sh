#!/bin/bash
# Create a non-root user for running Claude Code
USERNAME="claudeuser"

# Create user if it doesn't exist
if ! id "$USERNAME" &>/dev/null; then
    useradd -m -s /bin/bash "$USERNAME"
    echo "Created user: $USERNAME"
else
    echo "User $USERNAME already exists"
fi

# Copy root's claude config (including credentials) to the new user
if [ -d /root/.claude ]; then
    rm -rf /home/$USERNAME/.claude
    cp -r /root/.claude /home/$USERNAME/.claude
    chown -R $USERNAME:$USERNAME /home/$USERNAME/.claude
    chmod 600 /home/$USERNAME/.claude/.credentials.json
    echo "Claude credentials copied"
fi

# Install Claude CLI if not already present
if ! command -v claude &>/dev/null && [ ! -f /root/.local/bin/claude ]; then
    echo "Claude CLI not found, installing..."
    curl -fsSL https://claude.ai/install.sh | bash
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
    export PATH="$HOME/.local/bin:$PATH"
    echo "Claude CLI installed"
fi

# Copy the actual claude binary (not symlink) to /usr/local/bin
rm -f /usr/local/bin/claude
CLAUDE_REAL=$(readlink -f /root/.local/bin/claude)
if [ -f "$CLAUDE_REAL" ]; then
    cp "$CLAUDE_REAL" /usr/local/bin/claude
    chmod 755 /usr/local/bin/claude
    echo "Claude binary copied to /usr/local/bin/claude"
fi

# Give the user access to workspace via permissions (chown may fail on mounted volumes)
chmod -R a+rwX /workspace 2>/dev/null

# Copy claudedan.sh to the user's home so it's easy to find
cp /workspace/claudedan.sh /home/$USERNAME/claudedan.sh
chown $USERNAME:$USERNAME /home/$USERNAME/claudedan.sh
chmod +x /home/$USERNAME/claudedan.sh

echo "Switching to $USERNAME..."
echo "Once inside, run:  bash ~/claudedan.sh"
su - $USERNAME