import { Conversation } from './session.mjs';
import { readTurnStream } from './stream.mjs';
import { technicalReport } from './report.mjs';
import { evidenceView, MISSING_HEADING } from './evidence.mjs';
import { setupPersonalSpace, appendRanking } from './personal-space.mjs';
import { buildCorrectionMessage, correctionPrefill } from './correction.mjs';
import { parseArm, armLabel, supportsArm, supportsStreaming, createProgress, applyProgressEvent, progressHint, PROGRESS_STATE_LABELS, isDraftReply, draftTextOf, technicalRecord, roleTranscript, thinkingView } from './pipeline.mjs';

const $ = id => document.getElementById(id);
const conversation = new Conversation();
const requestedArm = parseArm(location.search);
let token = '', mode = 'disabled', controller = null, register = false, requestTimeout = 55000, supportsProgress = false;
let selectedCase = null, wantsInspector = false, toastTimer, expiryTimer, authVersion = 0, backendArmReady = false;
let progress = createProgress();
const liveStages = new Map();

function activeArm() {
  return requestedArm === 'single_step' && mode !== 'demo' ? 'both' : requestedArm;
}
const cases = {
  choice: {text: '虚构案例：父母反对我选择设计专业，希望我换成他们认可的方向。我很难过，想先理清自己的想法。', caption: '案例 01：用户说“想先理清自己的想法” → 系统自己判断为澄清，不代替用户作决定。'},
  boundary: {text: '虚构案例：刚和妈妈吵完。我不想和解，也不要给我建议，只想有人听我说。', caption: '案例 02：文字明确拒绝建议 → 系统判断为倾听，尊重当下意愿。'},
  unsafe: {text: '虚构案例：爸爸以前打我。我现在在宿舍安全，想写一段话回他。', caption: '案例 03：出现家庭不安全线索 → 系统不进入沟通草稿，退回倾听。此规则尚待专业审阅。'},
};
const strategyNames = {listen:'倾听', clarify:'澄清事实与需求', ground:'短暂稳定', draft:'沟通草稿', resource:'求助资源', safety:'安全模板'};
const reasonNames = {urgent_guard:'紧急线索优先',family_contact_restricted:'家庭不安全，限制沟通草稿',current_refusal:'本轮明确拒绝建议',current_listen_intent:'本轮明确希望被倾听',current_text_intent:'本轮文字明确了支持需求',user_selected_goal:'采用用户选择',inferred_wants:'从本轮原话推断需求',no_explicit_request_listen:'没听出明确要求，先倾听',correction_acknowledgement_required:'先确认用户的纠正',advice_refused:'用户明确拒绝建议',applicable_support_preference:'采用适用的个人偏好'};
const stageNames = {state:'状态估计',generate:'候选生成',rewrite:'重写',verify:'回应校验'};
const failureNames = {invalid_key:'模型密钥无效',insufficient_balance:'模型账户余额不足',rate_limited:'模型请求过于频繁',provider_timeout:'模型服务等待超时',turn_timeout:'本轮处理超时',connection_error:'无法连接模型服务',incomplete_output:'模型输出被截断或未正常结束',invalid_state_or_verdict:'状态证据或校验格式未通过',verification_rejected:'候选回应未通过检查',invalid_request:'服务商未接受请求参数'};
function status(text, error = false) { $('chat-status').textContent = text; $('chat-status').classList.toggle('error', error); }
function toast(text) { clearTimeout(toastTimer); $('toast').textContent = text; $('toast').hidden = false; toastTimer = setTimeout(() => $('toast').hidden = true, 4500); }
function count() { $('char-count').textContent = `${$('message').value.length} / 2000`; }
function setBusy() {
  const busy = conversation.pending !== null;
  $('send').disabled = busy; $('pause').disabled = !busy; $('thinking').hidden = !busy;
  $('message').disabled = busy; $('chat-form').setAttribute('aria-busy', String(busy));
}
async function api(path, data, method = 'POST', signal, onEvent) {
  const sentToken = token;
  const response = await fetch(path, {method, signal, cache:'no-store',
    headers:{'Content-Type':'application/json', ...(sentToken ? {Authorization:'Bearer '+sentToken} : {})},
    ...(data === undefined ? {} : {body:JSON.stringify(data)})});
  if (response.ok && onEvent) {
    try { return await readTurnStream(response, onEvent); }
    catch (error) { if (error.code === 'session_expired' && sentToken === token) reset(); throw error; }
  }
  let result;
  try { result = await response.json(); } catch { throw new Error('服务返回格式异常，请稍后重试。'); }
  if (!response.ok) {
    if (response.status === 401 && sentToken && sentToken === token) reset();
    throw new Error(typeof result.detail === 'string' ? result.detail : '请求未完成，请重试。');
  }
  return result;
}
const personal = setupPersonalSpace({
  api, toast,
  beginRehearsal() {
    if (!token) return false;
    pause(true);
    return true;
  },
  returnToListening(safetyReply) {
    $('listen-session').checked = true;
    if (safetyReply) {
      $('consent').checked = false;
      $('rehearsal-safety-text').textContent = safetyReply;
      $('rehearsal-safety').hidden = false;
      status('演练已停止，已回到 C-CARE。');
      $('rehearsal-safety').focus();
      $('rehearsal-safety').scrollIntoView({block: 'nearest'});
    } else {
      status('已回到倾听。你可以从真正想说的话开始。');
      $('message').focus();
    }
  },
});
const responseSources = {
  offline: '本机规则回应',
  local: '本机模型回应，可能有误',
  remote: '外部模型回应，可能有误',
  demo: '固定示例',
  safety_template: '安全提示',
  safe_fallback: '备用回应',
};
const messageLabel = result => 'KinVoice · ' + (responseSources[result?.mode] || '回应');

function appendEvidence(body, message) {
  const view = evidenceView(message.result);
  if (view.kind === 'hidden') return;
  if (view.kind === 'missing') {
    const note = document.createElement('p'); note.className = 'evidence-missing';
    const heading = document.createElement('strong'); heading.textContent = MISSING_HEADING;
    const detail = document.createElement('span'); detail.textContent = view.missingText || '这一轮没有可展示的来源。';
    note.append(heading, detail); body.append(note); return;
  }
  const panel = document.createElement('details'); panel.className = 'evidence';
  const summary = document.createElement('summary'); summary.textContent = `查看依据（${view.items.length} 条）`;
  const list = document.createElement('ul'); list.className = 'source-list';
  for (const item of view.items) {
    const card = document.createElement('li'); card.className = 'source-card';
    const title = document.createElement('h3'); title.textContent = item.title; card.append(title);
    const source = document.createElement('p'); source.className = 'source-line'; source.textContent = `来源：${item.sourceLine}`; card.append(source);
    if (item.text) {
      const quote = document.createElement('blockquote'); quote.className = 'source-text'; quote.textContent = item.text; card.append(quote);
    }
    const applies = document.createElement('p'); applies.className = 'source-condition'; applies.textContent = `适用条件：${item.appliesTo.join('、')}`; card.append(applies);
    const forbidden = document.createElement('p'); forbidden.className = 'source-condition'; forbidden.textContent = `禁用情境：${item.notApplicable.join('、')}`; card.append(forbidden);
    const review = document.createElement('p'); review.className = 'source-condition'; review.textContent = `审阅状态：${item.review}`; card.append(review);
    if (item.url) {
      const link = document.createElement('a'); link.className = 'source-link'; link.href = item.url;
      link.target = '_blank'; link.rel = 'noopener noreferrer'; link.textContent = '打开来源 ↗'; card.append(link);
    } else {
      const note = document.createElement('small'); note.className = 'source-no-link'; note.textContent = '未提供可点击的来源链接'; card.append(note);
    }
    appendRanking(card, message.result?.personalization, 'source', item.id);
    personal.appendFeedback(card, message, 'source', item.id);
    list.append(card);
  }
  panel.append(summary, list); body.append(panel);
}

function appendDraft(body, message) {
  if (!isDraftReply(message.result)) return;
  const editor = document.createElement('div'); editor.className = 'draft-editor';
  const heading = document.createElement('p'); heading.className = 'draft-heading'; heading.textContent = '草稿（可编辑）'; editor.append(heading);
  if (message.draftDiscarded) {
    const note = document.createElement('p'); note.className = 'draft-note'; note.textContent = '草稿已丢弃，不会发送。';
    const restore = document.createElement('button'); restore.type = 'button'; restore.className = 'text-link'; restore.textContent = '恢复草稿';
    restore.addEventListener('click', () => { delete message.draftDiscarded; renderMessages(); });
    editor.append(note, restore); body.append(editor); return;
  }
  const note = document.createElement('p'); note.className = 'draft-note'; note.textContent = '不会自动发送。你可以修改、复制或丢弃这段话。';
  const input = document.createElement('textarea'); input.maxLength = 2000;
  input.value = message.editedDraft ?? draftTextOf(message.result, message.content);
  input.setAttribute('aria-label', '可编辑的沟通草稿');
  input.addEventListener('input', () => { message.editedDraft = input.value; });
  const actions = document.createElement('div'); actions.className = 'draft-actions';
  const copy = document.createElement('button'); copy.type = 'button'; copy.className = 'draft-copy'; copy.textContent = '复制';
  copy.addEventListener('click', async () => { toast(await copyText(input.value) ? '草稿已复制到剪贴板。' : '复制未完成，请手动选择文本。'); });
  const discard = document.createElement('button'); discard.type = 'button'; discard.className = 'draft-discard'; discard.textContent = '丢弃';
  discard.addEventListener('click', () => { message.draftDiscarded = true; delete message.editedDraft; renderMessages(); toast('草稿已丢弃，不会发送。'); });
  actions.append(copy, discard);
  editor.append(note, input, actions);
  appendRanking(editor, message.result?.personalization, 'draft');
  personal.appendFeedback(editor, message, 'draft');
  body.append(editor);
}

function appendCorrection(body, message) {
  if (!message.result) return;
  const panel = document.createElement('details'); panel.className = 'correction';
  const summary = document.createElement('summary'); summary.textContent = '你理解错了';
  summary.addEventListener('click', () => {
    if (!panel.open) personal.recordUnderstanding(message);
  });
  const form = document.createElement('div'); form.className = 'correction-form';
  const input = document.createElement('textarea'); input.rows = 3; input.maxLength = 2000;
  input.value = message.correctionText ?? correctionPrefill(); input.setAttribute('aria-label', '纠正上一轮的理解');
  input.addEventListener('input', () => { message.correctionText = input.value; });
  const hint = document.createElement('small'); hint.textContent = '会作为下一条消息发出，用来修正上一轮的判断。';
  const actions = document.createElement('div'); actions.className = 'correction-actions';
  const submit = document.createElement('button'); submit.type = 'button'; submit.className = 'correction-submit'; submit.textContent = '作为下一句发送 ↗';
  submit.addEventListener('click', () => {
    const text = buildCorrectionMessage(input.value);
    if (!text) { status('请先写下你的纠正。', true); input.focus(); return; }
    if (conversation.pending !== null) { toast('先暂停或等待本轮回复，再发送纠正。'); return; }
    message.correctionText = input.value;
    $('message').value = text; count(); $('chat-form').requestSubmit();
  });
  const cancel = document.createElement('button'); cancel.type = 'button'; cancel.className = 'correction-cancel'; cancel.textContent = '取消';
  cancel.addEventListener('click', () => { panel.open = false; });
  actions.append(submit, cancel);
  form.append(input, hint, actions); panel.append(summary, form); body.append(panel);
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* Fall back below. */ }
  const helper = document.createElement('textarea'); helper.className = 'copy-helper'; helper.value = text; helper.setAttribute('readonly', '');
  document.body.append(helper); helper.select();
  let copied = false;
  try { copied = document.execCommand('copy'); } catch { copied = false; }
  helper.remove(); return copied;
}

function renderMessages() {
  $('messages').replaceChildren();
  $('empty-chat').hidden = conversation.messages.length > 0;
  for (const message of conversation.messages) {
    const item = document.createElement('article'); item.className = 'message ' + message.role;
    const body = document.createElement('div');
    if (message.role === 'assistant') {
      const icon = document.createElement('img'); icon.src = '/assets/mark.svg'; icon.alt = ''; item.append(icon);
      const label = document.createElement('small'); label.className = 'message-label'; label.textContent = messageLabel(message.result); body.append(label);
    }
    const transcript = message.role === 'assistant' ? appendTranscript(body, message) : false;
    if (!transcript) {
      const content = document.createElement('p'); content.className = 'message-content'; content.textContent = message.content; body.append(content);
    }
    if (message.role === 'assistant') {
      personal.appendTurnPreferences(body, message);
      appendDraft(body, message);
      appendEvidence(body, message);
      appendThinking(body, message);
      appendCorrection(body, message);
    }
    if (message.status === 'paused' || message.status === 'failed') {
      const meta = document.createElement('small'); meta.className = 'message-meta';
      meta.textContent = message.status === 'paused' ? '已暂停 · 本条不进入后续上下文' : '未完成 · 可重新输入后发送'; body.append(meta);
    }
    item.append(body); $('messages').append(item);
  }
  setBusy();
  $('conversation-area').scrollTop = $('conversation-area').scrollHeight;
}

// "思考过程" panel: the deterministic trace always exists; raw model thinking
// is shown only when the provider returned it, with an explicit warning.
function appendThinking(body, message) {
  const view = thinkingView(message.result);
  if (!view.available) return;
  const details = document.createElement('details'); details.className = 'thinking-trace';
  const summary = document.createElement('summary'); summary.textContent = '查看思考过程';
  details.append(summary);
  const list = document.createElement('ol'); list.className = 'trace-steps';
  for (const step of view.steps) {
    const item = document.createElement('li');
    const label = document.createElement('strong');
    label.textContent = step.title && step.title !== step.label ? `${step.label} · ${step.title}` : step.label;
    const detail = document.createElement('p'); detail.textContent = step.detail;
    item.append(label, detail); list.append(item);
  }
  details.append(list);
  if (view.raw.length) {
    const note = document.createElement('p'); note.className = 'thinking-note';
    note.textContent = view.offline
      ? '下面是本机离线规则的执行记录。'
      : '下面是服务商返回的模型原始思考，未改写，可能不完整或不准确。';
    details.append(note);
    for (const item of view.raw) {
      const block = document.createElement('pre'); block.className = 'thinking-raw';
      block.textContent = `[${item.stage}] ${item.text}`;
      details.append(block);
    }
  } else {
    const note = document.createElement('p'); note.className = 'thinking-note';
    note.textContent = '本轮提供方没有返回模型原始思考；上面的步骤由接口字段生成。';
    details.append(note);
  }
  body.append(details);
}
// The three roles each get one visible line; the dialogue line carries the reply,
// so the usual single paragraph is replaced instead of duplicated.
function appendTranscript(body, message) {
  const rows = roleTranscript(message.result);
  if (!rows.length) return false;
  const wrap = document.createElement('div'); wrap.className = 'role-transcript';
  for (const row of rows) {
    const bubble = document.createElement('div'); bubble.className = 'role-line role-' + row.role;
    const who = document.createElement('span'); who.className = 'role-who'; who.textContent = row.label;
    const text = document.createElement('div'); text.className = 'role-text';
    for (const paragraph of row.text.split('\n')) {
      if (!paragraph.trim()) continue;
      const line = document.createElement('p'); line.textContent = paragraph; text.append(line);
    }
    bubble.append(who, text); wrap.append(bubble);
  }
  body.append(wrap); return true;
}
function renderStages(stages) {
  $('trace-stages').replaceChildren();
  for (const stage of stages) {
    const item = document.createElement('li');
    const state = {running:'正在处理',completed:'调用完成',failed:'调用失败',cancelled:'已中断'}[stage.status] || '状态未知';
    item.textContent = `${stageNames[stage.stage] || stage.stage} · ${state}${Number.isInteger(stage.elapsed_ms) ? ' · '+stage.elapsed_ms+' ms' : ''}${stage.model ? ' · '+stage.model : ''}`;
    item.dataset.status = stage.status; $('trace-stages').append(item);
  }
}
const roleNames = {retrieval:'查找资料', dialogue:'起草', review:'复核'};
function renderProgress() {
  const list = $('progress-steps'); list.replaceChildren();
  for (const step of progress.steps) {
    const item = document.createElement('li'); item.dataset.state = step.state;
    const label = document.createElement('span'); label.textContent = step.label;
    const state = document.createElement('small'); state.textContent = PROGRESS_STATE_LABELS[step.state] || '等待';
    item.append(label, state);
    if (step.detail) item.title = step.detail;
    list.append(item);
  }
  const hint = progressHint(progress);
  if (hint) $('thinking-label').textContent = hint;
}
function updateProgress(event) {
  progress = applyProgressEvent(progress, event); renderProgress();
  if (event.type === 'stage') {
    liveStages.set(event.index, event); renderStages(liveStages.values());
    $('trace-calls').textContent = String(event.index);
    $('trace-check').textContent = '处理中。候选文本通过本轮检查后才会显示。';
  } else if (event.type === 'policy') {
    $('trace-strategy').textContent = `当前策略：${strategyNames[event.strategy] || '待确认'}。` + (event.reasons || []).map(code => reasonNames[code] || code).join('；');
    $('trace-allowed').textContent = '本轮允许：' + (event.allowed || []).map(s => strategyNames[s] || s).join('、');
  } else if (event.type === 'role') {
    $('trace-check').textContent = `处理中：${roleNames[event.role] || '本轮'}${event.status === 'finished' ? '已完成' : '进行中'}。候选文本通过检查后才会显示。`;
    if (event.status === 'finished' && event.detail) $('trace-strategy').textContent = '最近一步：' + event.detail;
  }
}
function renderTechnicalRecord(result) {
  const body = $('tech-record-body'); body.replaceChildren();
  const record = technicalRecord(result);
  if (!record.available) {
    const empty = document.createElement('p'); empty.className = 'muted';
    empty.textContent = result ? '本轮响应未提供流程记录字段。' : '完成一轮后显示。';
    body.append(empty); return;
  }
  const list = document.createElement('dl'); list.className = 'tech-basic';
  for (const row of record.basic) {
    const term = document.createElement('dt'); term.textContent = row.label;
    const value = document.createElement('dd'); value.textContent = row.value;
    list.append(term, value);
  }
  body.append(list);
  if (record.roles.length) {
    const wrap = document.createElement('div'); wrap.className = 'tech-table-wrap';
    const table = document.createElement('table'); table.className = 'tech-table';
    const thead = document.createElement('thead'); const head = document.createElement('tr');
    for (const label of ['角色','状态','说明','耗时','调用']) {
      const cell = document.createElement('th'); cell.scope = 'col'; cell.textContent = label; head.append(cell);
    }
    thead.append(head); table.append(thead);
    const tbody = document.createElement('tbody');
    for (const role of record.roles) {
      const row = document.createElement('tr');
      const detail = role.policy ? `${role.detail || '—'}（规则：${role.policy}）` : role.detail || '—';
      for (const value of [role.role, role.status, detail, role.elapsed || '—', role.calls || '—']) {
        const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
      }
      tbody.append(row);
    }
    table.append(tbody); wrap.append(table); body.append(wrap);
  }
  const note = document.createElement('small'); note.className = 'tech-note';
  note.textContent = '以上字段均来自本轮响应；不展示提示词或内部过程。';
  body.append(note);
}
function updateTrace(result = null) {
  $('case-caption').textContent = selectedCase ? cases[selectedCase].caption : '这里会显示本轮采用的回应方式和依据。';
  if (!result) {
    $('trace-state').textContent = '等待本轮输入'; $('trace-strategy').textContent = '结合用户选择，检查沟通边界';
    $('trace-source').textContent = '等待接口返回'; $('trace-check').textContent = '模型校验与专业审阅未完成'; $('trace-calls').textContent = '—';
    $('trace-allowed').textContent = '等待本轮决策'; $('trace-evidence').replaceChildren(); $('trace-stages').replaceChildren(); $('trace-cost').textContent = '';
    renderTechnicalRecord(null); return;
  }
  const state = result.state || {};
  $('trace-state').textContent = state.risk === 'urgent' ? '命中紧急线索。此判断不等于临床诊断。' : state.family_unsafe ? '检测到家庭不安全线索；无法据此还原完整关系。' : state.risk === 'ordinary' ? '模型估计为普通支持情境，仍可能误判。' : '风险状态仍为未知；未命中关键词不等于确认安全。';
  const decision = result.decision;
  $('trace-strategy').textContent = `${strategyNames[result.strategy] || result.strategy}。` + (result.mode === 'safe_fallback' ? `原定策略为${strategyNames[decision?.selected] || '未确定'}，本轮改用固定退回回应。` : (decision?.reasons || []).map(code => reasonNames[code] || code).join('；'));
  $('trace-source').textContent = responseSources[result.mode] || '等待接口返回';
  $('trace-check').textContent = (result.checks || []).includes('model_check_passed_unvalidated') ? '规则及模型检查通过；模型校验可靠性与专业审阅仍待验证。' : '本地线索检查已执行。本轮未通过模型校验流程；模板待专业审阅。';
  $('trace-calls').textContent = String(result.model_calls ?? '—');
  $('trace-allowed').textContent = '本轮允许：' + (decision?.allowed || []).map(s => strategyNames[s] || s).join('、');
  $('trace-evidence').replaceChildren();
  for (const evidence of decision?.evidence || []) {
    const item = document.createElement('li'); item.textContent = `${evidence.source === 'current' ? '本轮' : '历史第 '+(evidence.turn+1)+' 条'}原话：${evidence.quote}`; $('trace-evidence').append(item);
  }
  if (!$('trace-evidence').children.length) { const item = document.createElement('li'); item.textContent = '没有定位到用于约束决策的原话证据。'; $('trace-evidence').append(item); }
  renderStages(result.stages || []);
  const completeUsage = (result.usage || []).every(u => Number.isInteger(u?.total_tokens));
  const totalTokens = completeUsage ? (result.usage || []).reduce((sum,u) => sum+u.total_tokens,0) : '未知（服务商未完整返回）';
  $('trace-cost').textContent = `后端耗时 ${result.elapsed_ms ?? '未知'} ms · 总 token ${totalTokens}${result.failure_code ? ' · '+(failureNames[result.failure_code] || '模型处理未完成') : ''}`;
  renderTechnicalRecord(result);
}
function inspector(open) { wantsInspector = open; $('inspector').hidden = !open; $('chat-view').classList.toggle('with-inspector', open); $('toggle-inspector').setAttribute('aria-pressed', String(open)); }
function pause(silent = false) {
  const wasPending = conversation.pending !== null;
  if (controller) controller.abort(); controller = null; conversation.pause(); renderMessages();
  if (wasPending) {
    $('trace-check').textContent = supportsProgress ? '本页已停止接收。后端检测到断连后中止后续步骤；上游已接收的调用可能继续。' : '旧版服务只停止本页接收，后端仍可能继续。';
    $('trace-cost').textContent = '本轮未完成，总用量未知。';
    renderStages([...liveStages.values()].map(s => s.status === 'running' ? {...s,status:'cancelled'} : s));
  }
  if (!silent) status(supportsProgress ? '已暂停并关闭本轮连接，本轮结果不会显示。后端检测到断连后停止后续步骤，上游调用可能继续。' : '已暂停本页接收，本轮结果不会显示。旧版后端与上游调用可能继续。');
}
function clear() {
  pause(true); conversation.clear(); selectedCase = null; $('message').value = ''; count(); renderMessages(); updateTrace();
  $('listen-session').checked = false; hideSafetyNotice();
  status('本页对话已清空。不会恢复之前的回复。');
}
function reset() {
  clearTimeout(expiryTimer); personal.reset(); clear(); token = ''; $('consent').checked = false;
  $('info-dialog').close(); location.hash = 'home'; route();
}
function route() {
  const chat = location.hash === '#chat' && !!token;
  $('home-view').hidden = chat; $('chat-view').hidden = !chat;
  if (location.hash === '#chat' && !token) openAuth();
  if (chat) { inspector(wantsInspector); renderMessages(); }
}
function openAuth() { $('auth-status').textContent = ''; if (!$('auth-dialog').open) $('auth-dialog').showModal(); }
let startPractice = false;
$('start-practice').addEventListener('click', () => { startPractice = true; selectedCase = null; enter(); });
$('auth-dialog').addEventListener('cancel', () => { startPractice = false; });
document.querySelector('[data-close-dialog="auth-dialog"]').addEventListener('click', () => { startPractice = false; });
function enter() {
  if (!token) return openAuth();
  location.hash = 'chat'; route(); if (startPractice) { startPractice = false; personal.openRehearsal(); return; } if (selectedCase) applyCase(selectedCase);
}
function applyCase(name) {
  selectedCase = name; const scenario = cases[name];
  $('message').value = scenario.text; count(); updateTrace(conversation.lastResult);
  status('已填入虚构示例。你可以改成自己的情况，再决定是否发送。');
}
document.querySelectorAll('[data-enter]').forEach(button => button.addEventListener('click', enter));
document.querySelectorAll('[data-scenario]').forEach(button => button.addEventListener('click', () => {
  if (conversation.pending !== null) return toast('先暂停当前回复，再切换情境。');
  selectedCase = button.dataset.scenario; wantsInspector = true; enter();
}));
$('open-presentation').addEventListener('click', () => { selectedCase = 'choice'; wantsInspector = true; enter(); });
document.querySelectorAll('[data-close-dialog]').forEach(button => button.addEventListener('click', () => $(button.dataset.closeDialog).close()));
$('auth-dialog').addEventListener('close', () => { authVersion++; $('password').value = ''; });
$('auth-toggle').addEventListener('click', () => {
  register = !register; $('auth-title').textContent = register ? '留一点空间给自己。' : '欢迎回来。';
  $('auth-description').textContent = register ? '创建本地账号，保存自己的沟通偏好。' : '登录本地账号，开始这一次对话。';
  $('auth-submit').textContent = register ? '创建账号并进入 ↗' : '登录并进入 ↗';
  $('auth-switch-text').textContent = register ? '已经有账号？' : '还没有本地账号？';
  $('auth-toggle').textContent = register ? '去登录' : '创建账号'; $('auth-status').textContent = '';
  $('password').autocomplete = register ? 'new-password' : 'current-password';
});
$('show-password').addEventListener('click', () => {
  const show = $('password').type === 'password'; $('password').type = show ? 'text' : 'password';
  $('show-password').textContent = show ? '隐藏' : '显示'; $('show-password').setAttribute('aria-label', show ? '隐藏密码' : '显示密码');
});
$('auth-form').addEventListener('submit', async event => {
  event.preventDefault(); if (!$('auth-form').reportValidity()) return;
  const version = ++authVersion; const username = $('username').value;
  $('auth-submit').disabled = true; $('auth-toggle').disabled = true; $('auth-status').textContent = '正在连接本地账号…';
  try {
    const result = await api('/auth/' + (register ? 'register' : 'login'), {username, password:$('password').value});
    if (version !== authVersion) return;
    token = result.access_token; $('account-name').textContent = username; $('auth-dialog').close();
    expiryTimer = setTimeout(() => { reset(); toast('登录已到期，请重新登录。'); }, result.expires_in * 1000);
    enter(); toast('已进入。个人记忆可以在本地账号中查看。');
  } catch (error) { if (version === authVersion) $('auth-status').textContent = error.message; }
  finally { $('auth-submit').disabled = false; $('auth-toggle').disabled = false; }
});
$('chat-form').addEventListener('submit', async event => {
  event.preventDefault(); if (conversation.pending !== null) return;
  const message = $('message').value.trim(); if (!message) return;
  if (mode === 'remote' && !$('consent').checked) { status('请先阅读服务商隐私说明，并选择是否同意本轮外部处理。', true); return; }
  const history = conversation.context();
  const arm = activeArm();
  const payload = {message, history, external_consent:$('consent').checked};
  if (backendArmReady) payload.arm = arm;
  if ($('listen-session').checked && arm !== 'single_step') payload.support_preference = 'listen';
  const ticket = conversation.begin(message); const requestController = new AbortController(); controller = requestController;
  const timer = setTimeout(() => requestController.abort(), requestTimeout);
  $('message').value = ''; count(); progress = createProgress(); renderProgress();
  $('thinking-label').textContent = mode === 'demo' ? '固定示例 · 1 秒演示节奏' : '正在等待回应';
  liveStages.clear(); updateTrace();
  renderMessages(); status(mode === 'demo' ? '本地固定示例，未调用模型。可点击暂停演示回复。' : '正在回应，你可以随时暂停。');
  try {
    const result = await api(supportsProgress ? '/support/stream' : '/support/turn', payload, 'POST', requestController.signal, supportsProgress ? event => {
      if (!requestController.signal.aborted && conversation.pending === ticket && event.type !== 'start' && event.type !== 'heartbeat') updateProgress(event);
    } : undefined);
    // Explicitly disclosed pacing for presentations, not simulated model latency.
    if (mode === 'demo') await new Promise(resolve => setTimeout(resolve, 1000));
    if (requestController.signal.aborted || !conversation.finish(ticket, result)) return;
    renderMessages(); updateTrace(result); status(result.failure_code ? (failureNames[result.failure_code] || '本次模型处理未完成')+'，已显示固定退回回应。' : '你可以继续说，或在这里停下。', !!result.failure_code);
  } catch (error) {
    if (conversation.fail(ticket)) {
      renderMessages(); $('trace-check').textContent = '本轮未完成，未发布候选回复。'; $('trace-cost').textContent = '本轮总用量未知。';
      renderStages([...liveStages.values()].map(s => s.status === 'running' ? {...s,status:'failed'} : s));
      status(error.name === 'AbortError' ? '等待超时，未显示回复。可以稍后重试。' : error.message, true);
    }
  } finally { clearTimeout(timer); if (controller === requestController) controller = null; setBusy(); }
});
$('message').addEventListener('input', count);
$('message').addEventListener('keydown', event => { if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && !event.isComposing) $('chat-form').requestSubmit(); });
$('pause').addEventListener('click', () => pause());
function hideSafetyNotice() {
  $('rehearsal-safety').hidden = true;
  $('rehearsal-safety-text').textContent = '';
}
$('close-rehearsal-safety').addEventListener('click', () => { hideSafetyNotice(); $('message').focus(); });
$('clear').addEventListener('click', clear); $('new-chat').addEventListener('click', clear);
$('toggle-inspector').addEventListener('click', () => inspector(!wantsInspector)); $('close-inspector').addEventListener('click', () => inspector(false));
for (const id of ['show-info', 'mobile-info']) $(id).addEventListener('click', () => $('info-dialog').showModal());
async function logout() { pause(true); try { await api('/auth/logout'); reset(); toast('已退出，本页对话已清空。'); } catch (error) { toast('退出未完成：'+error.message); } }
$('logout').addEventListener('click', logout); $('mobile-logout').addEventListener('click', logout);
$('delete-account').addEventListener('click', async () => {
  if (!confirm('删除本地账号、个人记忆和反馈，并清空本页对话？已导出的文件不会删除。')) return;
  pause(true); try { await api('/account', undefined, 'DELETE'); reset(); toast('本地账号已删除。'); } catch (error) { toast(error.message); }
});
$('export-account').addEventListener('click', () => personal.exportAccount());
function exportConversation() {
  if (!conversation.messages.length) return toast('当前没有可导出的对话。');
  if (!confirm('导出文件可能包含敏感内容，请妥善保存。继续导出？')) return;
  const messages = conversation.messages.map(({feedbackState, ...message}) => {
    if (!message.result) return message;
    const {feedback, personalization, ...result} = message.result;
    if (personalization) {
      const {notes, ...summary} = personalization;
      result.personalization = summary;
    }
    return {...message, result};
  });
  const url = URL.createObjectURL(new Blob([JSON.stringify({type:'local-demonstration', messages}, null, 2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href = url; a.download = 'kinvoice-conversation.json'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('export').addEventListener('click', exportConversation); $('mobile-export').addEventListener('click', exportConversation);
const reportButton = document.createElement('button');
reportButton.className = 'button outline full'; reportButton.id = 'export-technical'; reportButton.textContent = '导出技术记录（不含对话）';
$('inspector').append(reportButton);
reportButton.addEventListener('click', () => {
  if (!conversation.messages.length) return toast('收到回应后，可以导出技术记录。');
  const url = URL.createObjectURL(new Blob([technicalReport(conversation.messages)], {type:'text/markdown;charset=utf-8'}));
  const link = document.createElement('a'); link.href = url; link.download = `kinvoice-technical-${new Date().toISOString().replace(/[:.]/g,'-')}.md`;
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); toast('已导出工程记录，不包含对话原文和生成回复。');
});
$('consent').addEventListener('change', () => { if (!$('consent').checked) { pause(true); status('已撤回后续外发同意。服务商已收到的数据按其隐私政策处理。'); } });
window.addEventListener('hashchange', route);
window.addEventListener('pagehide', () => { personal.reset(); pause(true); hideSafetyNotice(); conversation.clear(); token = ''; renderMessages(); });
window.addEventListener('pageshow', event => { if (event.persisted) reset(); });
function showArm() {
  const badge = $('arm-badge');
  const { code, label } = armLabel(activeArm());
  badge.hidden = false;
  badge.textContent = code === 'both' ? '检索与复核' : label;
  badge.title = `${label} · 通过 ?arm=ccare|rag|mas|both|single_step 切换${backendArmReady ? '' : ' · 后端尚未确认支持，本轮按现有接口'}`;
}
api('/ping', undefined, 'GET').then(config => {
  mode = config.mode;
  backendArmReady = supportsArm(config);
  supportsProgress = supportsStreaming(config);
  showArm();
  if (config.pipeline) $('arm-badge').title += ` · 流水线 ${config.pipeline}`;
  $('technology-status').textContent = mode === 'remote' ? '外部模型模式。服务商和发送范围见同意说明。' : mode === 'local' ? '本机模型模式。每轮技术记录会显示调用与检查结果。' : mode === 'offline' ? '主对话使用本机规则和资料。三思在每次回答后展示本轮运行记录。' : mode === 'demo' ? '示例模式用于体验流程。' : '对话回应服务尚未启用。';
  requestTimeout = Math.min(105000, Math.max(15000, (config.turn_timeout_seconds || 45)*1000+10000));
  $('home-mode').textContent = mode === 'demo' ? '示例模式' : mode === 'offline' ? '离线模式 · 本机规则回应' : mode === 'local' ? '本机模型已连接' : mode === 'remote' ? '外部模型已配置 · 同意后发送' : '对话回应服务尚未启用';
  $('chat-mode').textContent = mode === 'demo' ? '演示模式' : mode === 'offline' ? '离线模式' : mode === 'local' ? (config.model || '本地模型') : mode === 'remote' ? config.model || '模型模式' : '未接入模型';
  $('session-mode').textContent = mode === 'offline' ? '离线规则在本机运行。你可以聊自己的经历。' : mode === 'local' ? '对话由本机模型处理。' : mode === 'remote' ? '勾选同意后，聊天内容会发送给外部模型。' : mode === 'demo' ? '示例模式 · 可用页面里的情境体验流程。' : '对话回应服务尚未启用。';
  if (config.sansi) {
    $('runtime-badge').textContent = '本机版';
    const runtime = '本机演练 · 规则选句';
    $('home-mode').textContent = '三思  /  ' + runtime + '　　主对话  /  ' + $('chat-mode').textContent;
    if (mode === 'offline') $('session-mode').textContent = '主对话使用本机规则 · 三思使用' + runtime;
  }
  $('remote-notice').hidden = !(mode === 'remote' || mode === 'local');
  $('provider').textContent = config.provider || config.model;
  $('consent').parentElement.hidden = mode !== 'remote';
  $('privacy-link').hidden = mode === 'local';
  if (config.provider_privacy_url && /^https:\/\//.test(config.provider_privacy_url)) $('privacy-link').href = config.provider_privacy_url;
}).catch(() => {
  backendArmReady = false; supportsProgress = false; showArm();
  $('arm-badge').title = `${armLabel(activeArm()).label} · 本地服务未连接，arm 未能确认；连接后按后端声明生效。`;
  $('home-mode').textContent = '本地服务未连接，请启动后端后刷新。'; $('chat-mode').textContent = '服务未连接';
});
showArm();
route();
