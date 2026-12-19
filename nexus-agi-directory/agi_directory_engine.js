const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
  'how', 'i', 'in', 'is', 'it', 'me', 'of', 'on', 'or', 'please',
  'the', 'to', 'use', 'using', 'want', 'with'
]);

function tokenize(text) {
  return [...new Set(String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9_:/-]+/g, ' ')
    .split(/\s+/)
    .filter(word => word.length > 1 && !STOP_WORDS.has(word)))];
}

function textForService(service) {
  return [
    service.name,
    service.id,
    service.notes,
    ...(Array.isArray(service.capabilities) ? service.capabilities : [])
  ].filter(Boolean).join(' ');
}

function rankServices(directory, goal, options = {}) {
  const limit = Number.isInteger(options.limit) && options.limit > 0 ? options.limit : 10;
  const requiredCapabilities = Array.isArray(options.capabilities)
    ? options.capabilities.map(value => String(value).toLowerCase())
    : [];
  const goalTokens = tokenize(goal);

  return directory
    .filter(service => requiredCapabilities.every(capability =>
      Array.isArray(service.capabilities) &&
      service.capabilities.map(value => String(value).toLowerCase()).includes(capability)))
    .map(service => {
      const haystack = tokenize(textForService(service));
      const matchingTokens = goalTokens.filter(token =>
        haystack.some(word => word === token || word.includes(token) || token.includes(word)));
      const capabilityMatches = requiredCapabilities.filter(capability =>
        (service.capabilities || []).map(value => String(value).toLowerCase()).includes(capability)).length;
      const statusBonus = service.status === 'stable' ? 3 : service.status === 'beta' ? 1 : 0;
      const reputation = service.reputation && typeof service.reputation === 'object'
        ? Object.values(service.reputation).join(' ')
        : '';
      const reputationBonus = /adopt|widely|high|broad|enterprise|trust/i.test(reputation) ? 1 : 0;
      const score = matchingTokens.length * 2 + capabilityMatches * 4 + statusBonus + reputationBonus;

      return {
        score,
        service,
        matchedTerms: matchingTokens,
        reasons: [
          ...matchingTokens.map(term => `Matches goal term: ${term}`),
          ...requiredCapabilities.map(capability => `Provides capability: ${capability}`),
          service.status === 'stable' ? 'Production-stable status' : null,
          reputationBonus ? 'Positive ecosystem reputation' : null
        ].filter(Boolean)
      };
    })
    .filter(result => result.score > 0)
    .sort((a, b) => b.score - a.score ||
      String(a.service.name).localeCompare(String(b.service.name)))
    .slice(0, limit);
}

function analyzeGoal(goal) {
  const text = String(goal || '').trim();
  const tokens = tokenize(text);
  const capabilities = [];

  const patterns = {
    chat: /\b(chat|conversation|assistant|messages|respond|answer)\b/i,
    tools: /\b(tool|function calling|agent|execute|actions?|mcp)\b/i,
    vision: /\b(vision|image|picture|video|visual)\b/i,
    stream: /\b(stream|streaming|realtime|real-time)\b/i,
    embeddings: /\b(embed|embedding|vector|search|retrieval)\b/i,
    reasoning: /\b(reason|reasoning|analysis|solve|planning)\b/i,
    structured_outputs: /\b(json|schema|structured|form)\b/i,
    search_grounding: /\b(search|ground|current|web|research)\b/i
  };

  for (const [capability, pattern] of Object.entries(patterns)) {
    if (pattern.test(text)) capabilities.push(capability);
  }

  return {
    goal: text,
    keywords: tokens,
    inferredCapabilities: [...new Set(capabilities)]
  };
}

module.exports = { analyzeGoal, rankServices, tokenize };
