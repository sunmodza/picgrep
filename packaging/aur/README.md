# AUR package `picgrep-bin`

`PKGBUILD` installs the Linux release archive. Each release updates it and publishes it on the AUR (`.github/workflows/aur.yml`). Change it here, not on the AUR: the next release overwrites changes made there.

## Set up publishing (once)

1. Create an account on <https://aur.archlinux.org/register>.
2. Create a key that is used only for the AUR. Leave the passphrase empty, because the workflow cannot type one:

   ```bash
   ssh-keygen -t ed25519 -C picgrep-aur -f ~/.ssh/picgrep_aur
   ```

3. Paste the content of `~/.ssh/picgrep_aur.pub` into "SSH Public Key" in the AUR account settings.
4. Store the private key as a repository secret. In Bash:

   ```bash
   gh secret set AUR_SSH_PRIVATE_KEY --repo sunmodza/picgrep < ~/.ssh/picgrep_aur
   ```

   In PowerShell:

   ```powershell
   Get-Content -Raw "$HOME\.ssh\picgrep_aur" | gh secret set AUR_SSH_PRIVATE_KEY --repo sunmodza/picgrep
   ```

5. Publish the current version without waiting for a release:

   ```bash
   gh workflow run aur.yml --repo sunmodza/picgrep --ref main
   ```

Without the secret, the workflow tests the package and skips publishing.

## Publish a changed PKGBUILD for the same version

Increase `pkgrel`, merge, and run the command of step 5.
