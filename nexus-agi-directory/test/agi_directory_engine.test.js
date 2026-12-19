const test = require('node:test');
const assert = require('node:assert/strict');
const { analyzeGoal, rankServices } = require('../agi_directory_engine');

test('analyzeGoal infers chat and structured output capabilities', () => {
  const analysis = analyzeGoal('Build a chat assistant that returns JSON');
  assert.equal(analysis.goal, 'Build a chat assistant that returns JSON');
  assert.ok(analysis.inferredCapabilities.includes('chat'));
  assert.ok(analysis.inferredCapabilities.includes('structured_outputs'));
});

test('rankServices prefers stable services matching the goal', () => {
  const directory = [
    {
      name: 'Chat API',
      id: 'chat-api',
      capabilities: ['chat', 'structured_outputs'],
      status: 'stable',
      reputation: { quality: 'high reasoning' },
      notes: 'JSON chat assistant'
    },
    {
      name: 'Image API',
      id: 'image-api',
      capabilities: ['vision'],
      status: 'stable',
      notes: 'Image analysis'
    }
  ];

  const results = rankServices(directory, 'chat assistant with JSON', {
    capabilities: ['chat'],
    limit: 5
  });

  assert.equal(results.length, 1);
  assert.equal(results[0].service.id, 'chat-api');
  assert.ok(results[0].reasons.includes('Provides capability: chat'));
});

test('rankServices filters services that lack every required capability', () => {
  const directory = [
    { name: 'Chat', id: 'chat', capabilities: ['chat'], status: 'stable' },
    { name: 'Tools', id: 'tools', capabilities: ['tools'], status: 'stable' }
  ];

  const results = rankServices(directory, 'chat tools', {
    capabilities: ['chat', 'tools']
  });
  assert.equal(results.length, 0);
});
