terraform {
  required_version = ">= 1.6.0"

  required_providers {
    hcloud = {
      source  = "hetznercloud/hcloud"
      version = ">= 1.50.0, < 2.0.0"
    }
  }
}

provider "hcloud" {}

resource "hcloud_firewall" "omega" {
  name = "omega-research-node-firewall"

  rule {
    direction   = "in"
    protocol    = "tcp"
    port        = "22"
    source_ips  = var.ssh_source_cidrs
    description = "SSH only from explicitly approved source CIDRs"
  }

  rule {
    direction   = "in"
    protocol    = "icmp"
    source_ips  = ["0.0.0.0/0", "::/0"]
    description = "Allow ping for basic diagnostics"
  }
}

resource "hcloud_server" "omega" {
  name         = var.server_name
  image        = "ubuntu-24.04"
  server_type  = var.server_type
  location     = var.location
  firewall_ids = [hcloud_firewall.omega.id]
  backups      = var.enable_backups

  user_data = templatefile("${path.module}/cloud-init.yaml.tftpl", {
    omega_user     = var.omega_user
    admin_user     = var.admin_user
    ssh_public_key = trimspace(file(pathexpand(var.ssh_public_key_path)))
  })

  labels = {
    project = "genesismind-omega"
    role    = "persistent-research-node"
    managed = "terraform"
  }

  lifecycle {
    prevent_destroy = true
  }
}
