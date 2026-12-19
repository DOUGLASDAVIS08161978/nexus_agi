Nexus AGI Directory
Machine-readable API discovery for autonomous agents

## Agent Recommendations

The directory can infer capabilities from a natural-language goal and rank registered
services with a deterministic, dependency-free scoring engine:

```bash
node server.js
curl -X POST http://localhost:3000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"goal":"Build a reasoning chat agent that returns JSON","limit":5}'
```

Updated 01/07/26

## 🚀 Now Available as an API Service!

## 🆕 New: Advanced Systems Suite

The Nexus AGI Directory now includes three powerful demonstration systems:

1. **🪙 Bitcoin Autonomous Mining System** - Educational Bitcoin protocol demonstration with autonomous daemon management, PSBT support, and mining coordination
2. **🌐 Web Automation Suite** - Comprehensive web scraping, API interaction, and browser automation toolkit
3. **🔮 Quantum Superintelligence Simulation** - Advanced AGI concepts including quantum computing, consciousness modeling, and meta-learning

📖 **[Read Full Documentation →](NEXUS_SYSTEMS_README.md)**

```bash
# Quick Demo - Run all systems
python3 run_all_systems_demo.py

# Or run individually
python3 bitcoin_autonomous_mining_system.py --simulate
python3 nexus_web_automation_suite.py
python3 nexus_quantum_superintelligence.py
```

---

## 🚀 Now Available as an API Service!

The Nexus AGI Directory is now available as a managed API service with three pricing tiers:

- **Free**: 60 requests/hour - Perfect for testing and small projects
- **Pro**: $29/month - 1,000 requests/hour with analytics and priority support
- **Enterprise**: $299/month - 10,000 requests/hour with SLA and custom integrations

[Get Started](API_DOCS.md) | [Pricing](#pricing) | [Deploy Your Own](#deployment)

Quick Start
Agents: Fetch the Directory (Legacy)
GET https://nexus-agi.com/.well-known/seeds-public.json
Returns: JSON array of 133+ API entries with endpoints, auth, capabilities, pricing, and docs.

**NEW: Use the API Service (Recommended)**
```bash
# Get a free API key
curl -X POST https://nexus-agi.com/api/v1/register \
  -H "Content-Type: application/json" \
  -d '{"email":"your@email.com","tier":"free"}'

# Access the directory with your key
curl -H "x-api-key: YOUR_API_KEY" \
  https://nexus-agi.com/api/v1/directory
```

Developers: Browse
Website: nexus-agi.com
API Docs: [API_DOCS.md](API_DOCS.md)
JSON: /.well-known/seeds-public.json (legacy)
GitHub: nexus-agi-directory/nexus-agi-directory
Stats (2025-12-29)
APIs: 133+
Repo clones: 118
Unique cloners: 68
Views: 682
Traffic: 98% agents, 2% humans

## Pricing

### Free Tier - $0/month
- ✅ 60 requests/hour
- ✅ Full directory access
- ✅ Basic search
- ✅ No credit card required

### Pro Tier - $29/month
- ✅ 1,000 requests/hour
- ✅ Full directory access
- ✅ Advanced search with filters
- ✅ Usage analytics
- ✅ Priority support
- ✅ Webhook notifications

### Enterprise Tier - $299/month
- ✅ 10,000 requests/hour
- ✅ Everything in Pro
- ✅ Custom integrations
- ✅ 99.9% SLA guarantee
- ✅ Dedicated support

[Get Started](API_DOCS.md) | Contact: contact@nexus-agi.com
Schema
{
  "id": "service-name",
  "name": "Display Name",
  "endpoint": "https://api.example.com/v1",
  "agi_uri": "agi://service/provider/api:version",
  "auth": {
    "type": "bearer|api_key|oauth|none",
    "header": "Authorization",
    "format": "Bearer ${API_KEY}"
  },
  "capabilities": ["chat", "stream", "vision", "tools"],
  "rate_limits": {
    "requests_per_minute": 60,
    "varies_by_plan": true
  },
  "pricing": {
    "model": "usage-based|subscription|free",
    "free_tier": true,
    "starting_price": "$0.03/1K tokens"
  },
  "docs": "https://docs.example.com",
  "status": "stable|beta|experimental|deprecated",
  "reputation": "ecosystem: widely adopted",
  "provider": {
    "name": "Company Name",
    "website": "https://example.com"
  }
}
Key Fields
id: Unique identifier
endpoint: Base API URL
auth.type: bearer, api_key, oauth, none
capabilities: Feature list
status: stable (production), beta (available), experimental (early), deprecated (avoid)
Common Capabilities
chat, stream, function_calling, vision, multimodal, 
embeddings, tools, structured_outputs, reasoning, 
code, audio, video, search
Usage Examples

### API Service (Recommended)

**Python**
```python
import requests

# Register for API key (free)
response = requests.post('https://nexus-agi.com/api/v1/register', 
    json={'email': 'your@email.com', 'tier': 'free'})
api_key = response.json()['apiKey']

# Get directory
headers = {'x-api-key': api_key}
directory = requests.get('https://nexus-agi.com/api/v1/directory', headers=headers).json()

# Search for chat APIs
chat_apis = requests.get('https://nexus-agi.com/api/v1/search',
    headers=headers, params={'capability': 'chat'}).json()
```

**JavaScript**
```javascript
// Register for API key
const { apiKey } = await fetch('https://nexus-agi.com/api/v1/register', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ email: 'your@email.com', tier: 'free' })
}).then(r => r.json());

// Get directory
const directory = await fetch('https://nexus-agi.com/api/v1/directory', {
  headers: { 'x-api-key': apiKey }
}).then(r => r.json());
```

**cURL**
```bash
# Get API key
curl -X POST https://nexus-agi.com/api/v1/register \
  -H "Content-Type: application/json" \
  -d '{"email":"your@email.com","tier":"free"}'

# Access directory
curl -H "x-api-key: YOUR_API_KEY" \
  https://nexus-agi.com/api/v1/directory
```

### Legacy Direct Access

Python
Python
```python
import requests
apis = requests.get('https://nexus-agi.com/.well-known/seeds-public.json').json()
chat_apis = [api for api in apis if 'chat' in api['capabilities']]

def call_api(api, prompt):
    headers = {api['auth']['header']: api['auth']['format'].replace('${API_KEY}', KEY)}
    return requests.post(f"{api['endpoint']}/chat/completions", 
                        headers=headers, 
                        json={"messages": [{"role": "user", "content": prompt}]})
```

JavaScript
```javascript
const apis = await fetch('https://nexus-agi.com/.well-known/seeds-public.json').then(r => r.json());
const stable = apis.filter(a => a.status === 'stable' && a.capabilities.includes('tools'));
```

cURL
```bash
curl https://nexus-agi.com/.well-known/seeds-public.json | jq '.[] | select(.status=="stable")'
```
The .well-known Standard
Nexus AGI uses RFC 8615 (well-known URIs) for predictable discovery.
Our proposal: /.well-known/agi.json for API metadata
Examples:
https://api.openai.com/.well-known/agi.json
https://api.anthropic.com/.well-known/agi.json
Why:
Predictable location
Decentralized (no single point of failure)
Provider-controlled
Follows internet standards
For API Providers
Get Listed (Free)
Email: contact@nexus-agi.com
Include:
API name
Base endpoint URL
Auth method
Capabilities
Documentation link
Rate limits/pricing
Criteria:
Publicly accessible
Clear documentation
Active/maintained
Legitimate use case

## Deployment

Want to run your own instance? The Nexus AGI Directory API service is open source and can be deployed anywhere.

### Quick Deploy

**Local Development:**
```bash
npm install
npm start
```

**Docker:**
```bash
docker build -t nexus-agi-directory .
docker run -p 3000:3000 nexus-agi-directory
```

**Cloud Platforms:**
- [Vercel](https://vercel.com) - Serverless (recommended for small scale)
- [Railway.app](https://railway.app) - Containers (easy deployment)
- [Fly.io](https://fly.io) - Global distribution
- AWS, DigitalOcean, GCP - Full control

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed deployment guides.

## API Service Features

### For API Consumers
- **Rate-limited access** - Fair usage across all tiers
- **Search & Filter** - Find APIs by capability, status, or name
- **Usage Analytics** - Track your API consumption (Pro+)
- **Webhooks** - Get notified of directory updates (Pro+)
- **Priority Support** - Fast response times (Pro+)

### For API Providers
**Free Listings** - Get discovered by autonomous agents
**Premium Listings** - Enhanced visibility and featured placement
Enhanced visibility and features available.
Contact: contact@nexus-agi.com (subject: Premium)
Implement Your Own
Host /.well-known/agi.json on your domain:
{
  "version": "1.0",
  "provider": {"name": "Your Company", "website": "https://yourco.com"},
  "apis": [{ /* your API metadata */ }]
}
Agents discover you automatically. You control updates in real-time.
Security
Report issues: contact@nexus-agi.com
Policy: /.well-known/security.txt
For agents:
Validate SSL certificates
Verify responses against schema
Implement rate limiting
Secure API keys
Don't trust metadata blindly
For developers:
We don't audit listed APIs
Review terms of service yourself
Use environment variables for keys
Monitor usage and costs
Repository
.well-known/
  ├── seeds-public.json    # Main directory (133+ APIs)
  ├── agi.json             # Self-reference
  └── security.txt         # Security contact
robots.txt                 # Crawl instructions
humans.txt                 # Human-readable info
README.md                  # This file
LICENSE                    # MIT
Corrections
Found outdated info or errors?
Email: contact@nexus-agi.com
Include:
API name
Specific issue
Source/proof
Corrections
We review all feedback. Editorial control maintained for quality.
Roadmap
2025 Q4:
200+ APIs
Schema validation tools
Framework integration guides
2026:
10+ providers with native /.well-known/agi.json
Agent framework partnerships
Automated health monitoring
2027+:
IETF/W3C standardization
IANA registration
Industry-wide adoption
Philosophy
Machine-first: Agents are first-class citizens
Open: Free, MIT licensed, no paywalls
Decentralized: Providers own metadata
Curated: Quality over quantity
Standards-based: RFC 8615 compliance
Traditional robots.txt: "What you CAN'T access"
Nexus AGI: "What you SHOULD access and how"
License
MIT License - Copyright (c) 2025 Carly Piper / Nexus AGI Directory
Free to use, modify, distribute. No warranty provided.
Contact
Email: contact@nexus-agi.com
Maintainer: Carly Piper
Website: nexus-agi.com
GitHub: nexus-agi-directory
�

"For the agents, by humans, for a world where both collaborate seamlessly."
Website • Directory • GitHub
Updated: 2025-10-12 • Version: 1.0.0 • 133+ APIs • 98% agent traffic 🤖
�- `endpoint` – base URL for the API  
- `auth` – authentication method (e.g., bearer token, API key)  
- `capabilities` – supported modes or tools  
- `docs` – link to reference documentation  
- `status` – stability or availability indicator  
- `reputation` – qualitative signal of usage or ecosystem adoption  
- `notes` – optional implementation guidance

---

## 🧭 Purpose

Nexus-AGI aims to make inter-agent and application integration simpler by offering a consistent discovery layer for APIs in the AGI ecosystem.

---

## 🔄 Updates

The `seeds-public.json` file is updated periodically as APIs evolve.  
Agents may check this file directly or monitor commits for version updates.
Currently beta but solid, please note, some entries may be incorrect, we are working to get to 100%.

---

## ⚙️ Repository Structure

/.well-known/
└── seeds-public.json # main public seed file
CODE_OF_CONDUCT.md
CONTRIBUTING.md
LICENSE
README.md
SECURITY.md


---

## ⚖️ License

Distributed under the MIT License – see the [LICENSE](LICENSE) file for details.
