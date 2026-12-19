variable "server_name" {
  description = "Cloud server hostname."
  type        = string
  default     = "omega-research-node"
}

variable "server_type" {
  description = "Hetzner Cloud server type. Check current availability and pricing before apply."
  type        = string
  default     = "cx33"
}

variable "location" {
  description = "Hetzner Cloud location. Check server-type availability in the selected location."
  type        = string
  default     = "ash"
}

variable "ssh_public_key_path" {
  description = "Path to the SSH public key to install for the administrative account. The private key never leaves your machine."
  type        = string
  default     = "~/.ssh/id_ed25519.pub"
}

variable "admin_user" {
  description = "SSH administrator account created by cloud-init."
  type        = string
  default     = "omega-admin"
}

variable "ssh_source_cidrs" {
  description = "Trusted source IP CIDRs allowed to connect to SSH, e.g. [\"203.0.113.10/32\"]. Never use 0.0.0.0/0 for routine administration."
  type        = list(string)

  validation {
    condition     = length(var.ssh_source_cidrs) > 0
    error_message = "At least one trusted SSH source CIDR is required."
  }
}

variable "omega_user" {
  description = "Unprivileged Linux account used by OMEGA workloads."
  type        = string
  default     = "omega"
}

variable "enable_backups" {
  description = "Enable provider backups. This adds cost; leave false for the initial budget-conscious deployment and configure separate backups."
  type        = bool
  default     = false
}
