output "server_ipv4" {
  description = "Public IPv4 address. Keep SSH restricted to the configured source CIDRs."
  value       = hcloud_server.omega.ipv4_address
}

output "server_name" {
  value = hcloud_server.omega.name
}

output "ssh_command" {
  value = "ssh omega-admin@${hcloud_server.omega.ipv4_address}"
}
