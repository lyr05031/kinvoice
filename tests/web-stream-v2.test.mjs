import test from 'node:test';
import assert from 'node:assert/strict';
import { readTurnStream } from '../backend/app/ccare/web/stream.mjs';

const startV1 = { sequence: 1, type: 'start', protocol: 'ccare-stream-v1' };
const startV2 = { sequence: 1, type: 'start', protocol: 'ccare-stream-v2' };
const legacyFinal = { reply: '测试回复', mode: 'remote', checks: ['model_check_passed_unvalidated'], model_calls: 3 };
const pipelineFinal = {
  reply: '测试回复', mode: 'offline', strategy: 'listen', model_calls: 3, checks: ['local_guard'],
  arm: 'both', provider_kind: 'offline', pipeline_version: 'rag-mas-1.0',
  sources: [{ id: 'KB-LST-001', title: '片段' }],
  roles: [{ role: 'retrieval', status: 'ok', detail: '找到 1 条', elapsed_ms: 2, calls: 0 }],
  budget: { max_calls: 6, used_calls: 3, max_rewrites: 1, used_rewrites: 0, stop_reason: null },
  retrieval: { hit_ids: ['KB-LST-001'], used_ids: ['KB-LST-001'], missing_reason: null },
  corrections_applied: [], rewrites: 0, draft_text: null, stop_reason: null,
};

function response(events, step = 11) {
  const bytes = new TextEncoder().encode(events.map(event => typeof event === 'string' ? event : JSON.stringify(event)).join('\n') + '\n');
  let at = 0;
  return new Response(new ReadableStream({ pull(controller) {
    if (at === bytes.length) return controller.close();
    controller.enqueue(bytes.slice(at, at + step)); at = Math.min(bytes.length, at + step);
  } }), { headers: { 'content-type': 'application/x-ndjson' } });
}

test('v2 start accepts role events and a pipeline result superset', async () => {
  const events = [];
  const result = await readTurnStream(response([
    startV2,
    { sequence: 2, type: 'role', role: 'retrieval', status: 'started', detail: '查找资料' },
    { sequence: 3, type: 'role', role: 'retrieval', status: 'finished', detail: '找到 1 条' },
    { sequence: 4, type: 'stage', stage: 'generate', event: 'started', index: 1, status: 'running' },
    { sequence: 5, type: 'result', result: pipelineFinal },
  ], 3), event => events.push(event));
  assert.equal(result.arm, 'both');
  assert.equal(result.roles.length, 1);
  assert.deepEqual(result.retrieval.used_ids, ['KB-LST-001']);
  assert.equal(events.length, 4);
  assert.equal(events[0].type, 'start');
  assert.equal(events[1].type, 'role');
  assert.equal(events[1].status, 'started');
});

test('v2 keeps v1 payload compatibility but rejects malformed final results', async () => {
  await assert.rejects(readTurnStream(response([startV2, { sequence: 2, type: 'result', result: { ...pipelineFinal, checks: undefined } }])), /回应格式异常/);
  await assert.rejects(readTurnStream(response([startV2, { sequence: 2, type: 'result', result: { ...pipelineFinal, model_calls: 'three' } }])), /回应格式异常/);
});

test('v1 still accepts only the legacy modes, v2 allows offline/pipeline modes', async () => {
  const legacy = await readTurnStream(response([startV1, { sequence: 2, type: 'result', result: legacyFinal }]));
  assert.equal(legacy.mode, 'remote');
  await assert.rejects(readTurnStream(response([startV1, { sequence: 2, type: 'result', result: { ...legacyFinal, mode: 'offline' } }])), /回应格式异常/);
  const result = await readTurnStream(response([startV2, { sequence: 2, type: 'result', result: { ...legacyFinal, mode: 'pipeline' } }]));
  assert.equal(result.mode, 'pipeline');
});

test('unknown protocols and unknown event types are rejected', async () => {
  await assert.rejects(readTurnStream(response([{ sequence: 1, type: 'start', protocol: 'ccare-stream-v0' }])), /协议不匹配/);
  await assert.rejects(readTurnStream(response([startV2, { sequence: 2, type: 'mystery' }])), /未知进度记录/);
});

test('role events cannot smuggle a result or break sequence checks', async () => {
  await assert.rejects(readTurnStream(response([startV2, { sequence: 2, type: 'role', role: 'review', status: 'started', result: pipelineFinal }])), /提前结束/);
  await assert.rejects(readTurnStream(response([startV2, { sequence: 3, type: 'role', role: 'review', status: 'started' }])), /顺序异常/);
});
