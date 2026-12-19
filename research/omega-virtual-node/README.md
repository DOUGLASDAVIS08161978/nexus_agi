# OMEGA Virtual Research Node — prototype 0.1

This project provisions a persistent Ubuntu 24.04 cloud VM using the official Hetzner Cloud Terraform provider. RunPod is reserved for optional, short-lived GPU workers later; a RunPod CPU pod is a containerized pod rather than a conventional full VM, so it is not the best match for the persistent Linux host requirement.

## GitHub research basis
- `hetznercloud/terraform-provider-hcloud`: official Terraform provider; `hcloud_server` supports Ubuntu images, SSH key injection, firewalls and cloud-init `user_data`.
- `canonical/cloud-init`: standard cloud-instance initialization and package/user/service setup.
- `docker/compose`: reproducible multi-container application definition; Compose is installed on the host for later use.
- `runpod/terraform-provider-runpod`: official RunPod REST API v2 Terraform provider; suitable for a separately provisioned GPU pod when needed. Its 2.x README states 1.x is no longer compatible after the REST v1 shutdown date.

The implementation uses the provider contracts inspected from the repositories above; no upstream source code is copied into this project.

## Architecture
- Persistent CPU VM: Ubuntu 24.04, default `cx33` server type (verify current availability/pricing in your selected location before apply).
- SSH: only port 22, restricted by a required source CIDR list; no public application ports are opened.
- Host: Docker, Compose plugin, Git, Python venv, UFW and fail2ban installed by cloud-init.
- Workload account: unprivileged `omega` account; deliberately not added to the Docker group because Docker access is effectively root access.
- GPU: not provisioned by this base configuration. Use an on-demand RunPod GPU worker later and mount or transfer only explicitly approved data.

## Prerequisites
1. A Hetzner Cloud project and API token with permission to create servers and firewalls.
2. An SSH public/private key pair on your computer (the public key is read by Terraform; the private key is never uploaded).
3. Terraform >= 1.6.
4. Your current public IP in CIDR form, normally `x.x.x.x/32`.

Export the token without placing it in source control:

```bash
export HCLOUD_TOKEN='your-token'
```

Then:

```bash
cd research/omega-virtual-node/infra/hetzner
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars: SSH public-key path and your real public IP /32.
terraform init
terraform fmt -check
terraform validate
terraform plan
```

Review the plan and current provider prices. Only then, if you intentionally want to create a billable server, run:

```bash
terraform apply
```

`prevent_destroy = true` is intentional. To destroy the VM later, remove that lifecycle guard deliberately after making and verifying backups.

## Cost simulation
The script never contacts a provider and never provisions resources. Supply actual current prices from the provider console:

```bash
python3 scripts/cost_simulator.py \
  --cpu-hourly-usd 0.025 \
  --storage-monthly-usd 5 \
  --gpu-hourly-usd 0.40 \
  --gpu-hours 20 \
  --budget-usd 100
```

The prices above are illustrative test inputs only, not current provider quotes. The estimate assumes 730 hours per month and excludes taxes, egress, snapshots, backups, IP fees and billing-specific rules.

## Validation
```bash
python3 -m unittest discover -s tests -v
python3 scripts/cost_simulator.py --cpu-hourly-usd 0.025 --storage-monthly-usd 5 --budget-usd 100
```

Terraform validation requires Terraform installed and does not create cloud resources. `terraform plan` requires a configured account/token and can query the provider; `terraform apply` creates billable infrastructure.

## Security notes
- Do not commit `terraform.tfvars`, Terraform state, API tokens or SSH private keys.
- Restrict SSH to a trusted CIDR. The cloud firewall and host UFW are both enabled.
- Do not expose Docker, databases, Jupyter or agent-control APIs publicly.
- Do not put the `omega` account in the `docker` group.
- Run untrusted model-generated code in disposable, resource-limited workers with no secrets and no host mounts; a basic Docker container alone is not a complete security boundary.
- Configure an independent encrypted backup target before storing irreplaceable research data.
