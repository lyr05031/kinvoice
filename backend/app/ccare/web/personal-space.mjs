import { sourceView } from './evidence.mjs';

const $ = id => document.getElementById(id);
const scenes = {exam: '家里催考研', career: '家里催就业', general: '常见情境'};
const kinds = {support: '支持方式', draft_style: '草稿长短', expression: '留下的表达', fact: '事实'};
const preferences = {listen: '先倾听', clarify: '先梳理', short: '短句', detailed: '详细一些'};
const statuses = {pending: '待确认', confirmed: '已确认', revoked: '已撤回'};
const feedbackLabels = {irrelevant: '资料不相关', too_long: '草稿太长', useful: '草稿有用', prefer_listen: '希望先倾听'};
const rankingReasons = {current_request: '本轮明确要求', confirmed_memory: '已确认的偏好', session_choice: '本次对话的选择', feedback: '同情境反馈', default: '默认顺序'};
const reviewLabels = {rule_passed: '规则审核通过'};
const practiceStates = new Set(['practice', 'feedback', 'clarify']);

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, action, primary = false) {
  const node = el('button', text, primary ? 'button small' : 'button small outline');
  node.type = 'button';
  if (action) node.addEventListener('click', action);
  return node;
}

function select(options, value) {
  const node = el('select');
  for (const [key, label] of options) node.add(new Option(label, key));
  if (value !== undefined) node.value = value;
  return node;
}

function field(label, control) {
  const node = el('label', label, 'feature-field');
  node.append(control);
  return node;
}

function valueControl(kind, value) {
  if (kind === 'support' || kind === 'draft_style') {
    const keys = kind === 'support' ? ['listen', 'clarify'] : ['short', 'detailed'];
    return select(keys.map(key => [key, preferences[key]]), value);
  }
  const node = el('textarea');
  node.rows = 2;
  node.maxLength = 500;
  node.required = true;
  if (value) node.value = value;
  return node;
}

function formattedValue(memory) {
  return (memory.kind === 'support' || memory.kind === 'draft_style')
    ? preferences[memory.value] || memory.value : memory.value;
}

function details(label, ...content) {
  const node = el('details', '', 'personal-details');
  node.append(el('summary', label), ...content);
  return node;
}

function numberLabel(value) {
  return Number.isFinite(value) ? value.toFixed(2) : '—';
}

export function appendRanking(parent, personalization, kind, id) {
  if (kind === 'source') {
    const source = personalization?.sources?.[id];
    if (!source) return;
    parent.append(el('p', '检索匹配分 ' + numberLabel(source.match_score) + ' · 排序分 ' + numberLabel(source.ranking_score)
      + ' · 同情境反馈 ' + source.feedback_count + ' 条', 'feature-note'));
    return;
  }
  const draft = personalization?.draft;
  if (!draft || !Array.isArray(draft.candidates)) return;
  const list = el('ul');
  for (const candidate of draft.candidates) {
    const review = reviewLabels[candidate.review];
    list.append(el('li', (preferences[candidate.style] || candidate.style)
      + ' · 同情境反馈 ' + candidate.count + ' 条'
      + (candidate.count >= 2 && Number.isFinite(candidate.feedback_score) ? ' · 净反馈分 ' + numberLabel(candidate.feedback_score) : ' · 反馈样本不足')
      + (review ? ' · ' + review : '')));
  }
  parent.append(details('草稿排序依据', el('p', '采用' + preferences[draft.selected] + ' · ' + (rankingReasons[draft.basis] || ''), 'feature-note'), list));
}

export function setupPersonalSpace({api, toast, beginRehearsal, returnToListening}) {
  const rehearsal = $('rehearsal-dialog');
  const memory = $('memory-dialog');
  const rehearsalBody = $('rehearsal-body');
  const memoryBody = $('memory-body');
  let rehearsalState = null;
  let rehearsalRequest = null;
  let pauseOnClose = false;
  let memoryBusy = false;
  let memoryVersion = 0;
  let sessionVersion = 0;

  const request = (path, data, method) => api(path, data, method, AbortSignal.timeout(26000));

  function rehearsalAction(text, action, data = {}, primary = false) {
    return button(text, () => changeRehearsal(action, typeof data === 'function' ? data() : data), primary);
  }

  async function changeRehearsal(action, data = {}) {
    if (rehearsalRequest) return rehearsalRequest;
    const version = sessionVersion;
    const status = $('rehearsal-status');
    status.textContent = action === 'reply' ? '教练在看这句回答…' : '';
    rehearsalBody.setAttribute('aria-busy', 'true');
    rehearsalRequest = (async () => {
      try {
        const nextState = action
          ? await request('/rehearsal', {action, version: rehearsalState.version, ...data}, 'POST')
          : await request('/rehearsal', undefined, 'GET');
        if (version !== sessionVersion) return;
        status.textContent = '';
        rehearsalState = nextState;
        if (rehearsal.open && action && nextState.state === 'handoff') {
          rehearsal.close();
          rehearsalBody.replaceChildren();
          returnToListening(nextState.safety_reply);
        } else if (rehearsal.open) {
          renderRehearsal(nextState);
        }
        return nextState;
      } catch (error) {
        if (version === sessionVersion) status.textContent = error.message + (action ? ' 可以关闭三思后重新打开。' : '');
      }
    })();
    try {
      return await rehearsalRequest;
    } finally {
      if (version === sessionVersion) {
        rehearsalBody.removeAttribute('aria-busy');
        rehearsalRequest = null;
        if (pauseOnClose) {
          pauseOnClose = false;
          if (practiceStates.has(rehearsalState?.state)) await changeRehearsal('pause');
        }
      }
    }
  }

  function leaveRehearsal() {
    rehearsal.close();
    rehearsalBody.replaceChildren();
    if (rehearsalRequest) {
      pauseOnClose = true;
    } else if (practiceStates.has(rehearsalState?.state)) {
      changeRehearsal('pause');
    }
  }

  function renderRehearsal(state) {
    const controls = el('div', '', 'feature-actions practice-actions');
    const exit = button('退出演练', async () => {
      const result = await changeRehearsal('reset');
      if (result?.state === 'choose') leaveRehearsal();
    });
    rehearsalBody.replaceChildren();
    rehearsal.scrollTop = 0;
    rehearsal.dataset.phase = state.state;
    const trace = state.trace;
    $('rehearsal-mode').textContent = trace ? '本机演练 / 规则选句' : '本机演练';
    if (state.state === 'choose') {
      const goal = select([...state.goals.map(item => ['pause/' + item.id, item.label]),
        ...state.plan_goals.map(item => ['plan/' + item.id, item.label])]);
      const branch = select(state.branches.map(item => [item.id, item.label]), 'probe');
      const readiness = readinessControl();
      const start = rehearsalAction('开始演练', 'start', () => {
        const [kind, scene] = goal.value.split('/');
        return {scene, goal: kind, branch: branch.value, ...rating(readiness)};
      }, true);
      controls.append(start, rehearsalAction('切回倾听', 'listen'));
      rehearsalBody.append(el('h3', '这次，想和家里练哪句话？', 'choose-lead'),
        el('p', '先试着回答一句。看过教练的反馈，可以换个说法再试，也可以接着聊。', 'panel-intro'),
        field('想练的目标', goal), field('对方的反应', branch), field('练习前的沟通准备度（自评，选填）', readiness));
      rehearsalBody.append(controls);
      return;
    }

    if (state.state === 'paused') {
      rehearsalBody.append(el('h3', state.label, 'choose-lead'), el('p', '演练已暂停。', 'feature-note'));
      controls.append(rehearsalAction('继续演练', 'resume', {}, true), rehearsalAction('结束演练', 'end'),
        rehearsalAction('切回倾听', 'listen'), exit);
      rehearsalBody.append(controls);
      return;
    }
    if (state.state === 'handoff') {
      rehearsalBody.append(el('p', '演练已停止。', 'feature-note'));
      controls.append(rehearsalAction('选新的目标', 'reset', {}, true), rehearsalAction('切回倾听', 'listen'));
      rehearsalBody.append(controls);
      return;
    }
    if (state.state === 'clarify') {
      rehearsalBody.append(el('p', '先停一下。刚才那句说的是你现在遇到的真实风险，还是模拟台词？', 'safety-notice'));
      controls.append(rehearsalAction('这是现实中的风险', 'real', {}, true),
        rehearsalAction('这是模拟台词', 'simulated'), rehearsalAction('暂停演练', 'pause'),
        rehearsalAction('结束演练', 'end'), rehearsalAction('切回倾听', 'listen'), exit);
      rehearsalBody.append(controls);
      return;
    }

    const heading = el('div', '', 'practice-heading');
    const finished = state.state === 'ended';
    heading.append(el('h3', state.label), el('span', finished ? '练习回顾 · 共 ' + state.completed + ' 次回答'
      : '第 ' + state.question_no + ' 问  /  ' + state.branches.find(b => b.id === state.branch).label));
    rehearsalBody.append(heading);
    const prompt = el('div', '', 'parent-line');
    prompt.append(el('strong', '模拟家长'), el('p', state.lines[0].text));
    if (!finished || state.coach) rehearsalBody.append(prompt);

    const last = state.rounds.at(-1);
    if (state.state === 'practice') {
      if (last) rehearsalBody.append(el('p', '上次回答  ·  ' + last.text, 'last-answer'));
      const input = el('textarea');
      input.rows = 3;
      input.maxLength = 500;
      input.required = true;
      input.placeholder = '试着说出你最想让他们听到的那一句。';
      const form = el('form', '', 'practice-reply');
      const submit = button('提交我的回应', null, true);
      submit.type = 'submit';
      form.append(field('用自己的话回一句', input), submit);
      form.addEventListener('submit', event => {
        event.preventDefault();
        if (input.value.trim()) changeRehearsal('reply', {text: input.value.trim()});
      });
      rehearsalBody.append(form);
      input.focus({preventScroll:true});
    }
    if (state.coach && last) {
      const comparison = el('div', '', 'attempts');
      const previous = state.rounds.at(-2);
      const same = previous && previous.question_no === last.question_no;
      if (previous) comparison.append(attemptCard(previous, same ? '上一次' : '上一问', false));
      comparison.append(attemptCard(last, previous ? '这一次' : '我的回答', true));
      rehearsalBody.append(comparison);
      if (state.rounds.length > 2) {
        const lines = state.rounds.slice(0, -2).map(r => el('p', '第 ' + r.number + ' 次  ·  ' + r.question + '  /  ' + r.text));
        rehearsalBody.append(details('更早的回答（最近 8 次）', ...lines));
      }
      appendCoach(state.coach, trace);
    }
    if (finished) {
      const before = state.readiness_before, after = state.readiness_after;
      if (before !== null || after !== null) rehearsalBody.append(el('p',
        '准备度自评 · 练习前 ' + (before ?? '未填') + ' · 练习后 ' + (after ?? '未填'), 'feature-note'));
      if (state.can_keep) {
        const keep = select([
          ['expression', '留下我刚才的表达'], ['short', '这类草稿用短句'],
          ['detailed', '这类草稿写详细一些'], ['listen', '遇到类似情境时先倾听'],
        ]);
        const line = el('div', '', 'feature-actions');
        line.append(field('想留下什么', keep), rehearsalAction('生成待确认记忆', 'keep', () => ({keep: keep.value}), true));
        rehearsalBody.append(line);
      }
      if (state.memory_proposal) {
        const proposal = state.memory_proposal;
        const card = el('div', '', 'memory-entry');
        card.append(el('h3', statuses[proposal.status] + '记忆'), el('p', formattedValue(proposal)),
          el('p', proposal.evidence, 'feature-note'),
          button(proposal.status === 'pending' ? '前往确认记忆' : '查看这条记忆',
            () => { leaveRehearsal(); openMemory(proposal.id); }, true));
        rehearsalBody.append(card);
      }
      controls.append(rehearsalAction('练一个新场景', 'reset'), rehearsalAction('切回倾听', 'listen'), exit);
      rehearsalBody.append(controls);
      return;
    }

    const readiness = readinessControl();
    if (state.state === 'feedback') {
      const draft = el('textarea');
      draft.value = state.coach.rewrite;
      draft.maxLength = 500;
      draft.rows = 2;
      draft.required = true;
      const edit = el('form', '', 'reply-edit');
      edit.append(field('换个说法试试（可编辑）', draft));
      const submit = button('用这句再练', null, true);
      submit.type = 'submit';
      const next = rehearsalAction('接着练下一问', 'continue');
      const row = el('div', '', 'feature-actions');
      row.append(submit, next, rehearsalAction('自己重新写', 'retry'));
      edit.append(row);
      edit.addEventListener('submit', async event => {
        event.preventDefault();
        const text = draft.value.trim();
        if (!text || rehearsalRequest) return;
        const result = await changeRehearsal('retry');
        if (result?.state === 'practice' && rehearsal.open) {
          const input = rehearsalBody.querySelector('textarea');
          if (input) input.value = text;
          await changeRehearsal('reply', {text});
        }
      });
      rehearsalBody.append(edit);
    }
    const branch = select(state.branches.map(item => [item.id, item.label]), state.branch);
    const options = el('div', '', 'feature-actions');
    options.append(field('换一个分支', branch), rehearsalAction('演练此分支', 'switch', () => ({branch: branch.value})),
      rehearsalAction('切回倾听', 'listen'), exit);
    if (state.state === 'feedback') controls.append(field('练习后的沟通准备度（自评，选填）', readiness));
    controls.append(rehearsalAction('暂停演练', 'pause'), rehearsalAction('结束演练', 'end', () => rating(readiness)));
    rehearsalBody.append(controls, details('更多选项 · 换分支或退出', options));
  }

  function attemptCard(round, label, current) {
    const card = el('section', '', current ? 'attempt current' : 'attempt');
    card.append(el('strong', label + '  /  ' + String(round.number).padStart(2, '0')),
      el('p', round.text, 'attempt-text'));
    const marks = el('div', '', 'marks');
    for (const mark of round.marks) {
      const tone = mark.label === '语气';
      const label = tone ? (mark.hit ? '未见指责词' : '出现指责词')
        : (mark.phrase === '前文' ? '前文 · ' : mark.hit ? '' : '缺') + mark.label;
      const node = el('span', (mark.hit ? '✓ ' : '') + label, mark.hit ? 'marked' : 'unmarked');
      if (mark.phrase) node.title = mark.phrase;
      marks.append(node);
    }
    card.append(marks, el('p', round.feedback, 'feedback-text'));
    return card;
  }

  function appendCoach(coach, trace) {
    const row = el('div', '', 'coach-links');
    if (coach.sources?.length) {
      const list = el('ul');
      for (const source of coach.sources) {
        const item = sourceView(source);
        if (!item) continue;
        const li = el('li');
        li.append(el('strong', item.title), el('p', item.sourceLine), el('p', item.text));
        if (item.url) {
          const link = el('a', '打开来源', 'source-link');
          link.href = item.url;
          link.target = '_blank';
          link.rel = 'noopener noreferrer';
          li.append(link);
        }
        list.append(li);
      }
      row.append(details('查看教练依据 · ' + coach.sources[0].id, list));
    } else row.append(el('p', '本轮没有匹配到可引用的资料。', 'feature-note'));
    const stages = {screen:'情境检查', observe:'标记原话', retrieve:'知识检索', verify:'核对出处', options:'生成候选句', select:'选择追问'};
    row.append(details('本轮运行记录', el('p', trace.steps.map(s => stages[s] || s).join(' → ')),
      el('p', '本机流程' + ' · ' + trace.ms + ' ms · 从 ' + trace.candidates + ' 句中选择第 ' + (trace.selection + 1) + ' 句'),
      el('p', '调用编号  ' + trace.id)));
    rehearsalBody.append(row);
  }

  function readinessControl() {
    return select([['', '请选择'], ['1', '1 · 还没准备好'], ['2', '2'], ['3', '3'],
      ['4', '4'], ['5', '5 · 已准备好']]);
  }
  const rating = input => input.value ? {readiness: Number(input.value)} : {};

  async function openRehearsal() {
    if (!beginRehearsal()) return;
    while (rehearsalRequest) await rehearsalRequest;
    if (rehearsal.open) return;
    rehearsalBody.replaceChildren(el('p', '正在打开三思…', 'feature-note'));
    rehearsal.showModal();
    changeRehearsal();
  }

  async function loadMemories(version, focusId) {
    const response = await request('/personal/memories', undefined, 'GET');
    if (version === memoryVersion && memory.open) renderMemories(response.memories, focusId);
  }

  async function openMemory(focusId) {
    if (!memory.open) memory.showModal();
    const version = ++memoryVersion;
    $('memory-status').textContent = '';
    memoryBody.replaceChildren(el('p', '正在读取个人记忆…', 'feature-note'));
    try {
      await loadMemories(version, focusId);
    } catch (error) {
      if (version === memoryVersion) $('memory-status').textContent = error.message;
    }
  }

  async function mutateMemory(path, data, method, success) {
    if (memoryBusy) return;
    const version = memoryVersion;
    memoryBusy = true;
    memoryBody.setAttribute('aria-busy', 'true');
    const status = $('memory-status');
    status.textContent = '';
    try {
      const item = await request(path, data, method);
      if (version !== memoryVersion) return;
      await loadMemories(version, item.id);
      if (version === memoryVersion) status.textContent = success;
    } catch (error) {
      if (version === memoryVersion) status.textContent = error.message;
    } finally {
      if (version === memoryVersion) {
        memoryBusy = false;
        memoryBody.removeAttribute('aria-busy');
      }
    }
  }

  function renderMemories(items, focusId) {
    memoryBody.replaceChildren();
    let focus;
    for (const item of items) {
      const entry = el('article', '', 'memory-entry');
      entry.tabIndex = -1;
      entry.append(el('h3', kinds[item.kind] + ' · ' + statuses[item.status]),
        el('p', formattedValue(item), 'memory-value'),
        el('p', '适用情境 · ' + scenes[item.scene], 'feature-note'),
        el('p', '依据 · ' + item.evidence, 'feature-note'));
      const updated = new Date(item.updated_at);
      if (!Number.isNaN(updated.getTime())) entry.append(el('p', '更新于 ' + updated.toLocaleString('zh-CN'), 'feature-note'));
      const actions = el('div', '', 'feature-actions');
      const path = '/personal/memories/' + encodeURIComponent(item.id);
      const patch = (action, success, fields = {}) => mutateMemory(path,
        {action, updated_at: item.updated_at, ...fields}, 'PATCH', success);
      if (item.status === 'pending') actions.append(button('确认记忆', () => patch('confirm', '记忆已确认。'), true));
      if (item.status === 'confirmed') actions.append(button('撤回记忆', () => patch('revoke', '记忆已撤回。')));
      const edit = el('form', '', 'memory-edit');
      edit.hidden = true;
      const value = valueControl(item.kind, item.value);
      const save = button('保存为待确认', null, true);
      save.type = 'submit';
      const cancel = button('取消更正', () => { edit.hidden = true; });
      const saveActions = el('div', '', 'feature-actions');
      saveActions.append(save, cancel);
      edit.append(field('更正成什么', value), saveActions);
      edit.addEventListener('submit', event => {
        event.preventDefault();
        if (value.value.trim()) patch('correct', '已更新，确认后生效。', {value: value.value.trim()});
      });
      actions.append(button('更正', () => { edit.hidden = false; value.focus(); }),
        button('删除', () => {
          if (confirm('删除这条记忆？')) mutateMemory(path, undefined, 'DELETE', '记忆已删除。');
        }));
      entry.append(actions, edit);
      memoryBody.append(entry);
      if (item.id === focusId) focus = entry;
    }
    if (!items.length) memoryBody.append(el('p', '这里还没有个人记忆。', 'feature-note'));
    memoryBody.append(memoryForm());
    if (focus) focus.focus();
  }

  function memoryForm() {
    const form = el('form', '', 'memory-edit');
    const scene = select(Object.entries(scenes));
    const kind = select(Object.entries(kinds));
    const valueField = el('div');
    let value;
    function updateControl() {
      value = valueControl(kind.value);
      valueField.replaceChildren(field('记忆内容', value));
    }
    kind.addEventListener('change', updateControl);
    updateControl();
    const save = button('添加待确认记忆', null, true);
    save.type = 'submit';
    form.append(field('适用情境', scene), field('记忆类型', kind), valueField, save);
    form.addEventListener('submit', event => {
      event.preventDefault();
      if (value.value.trim()) mutateMemory('/personal/memories', {scene: scene.value, kind: kind.value, value: value.value.trim()},
        'POST', '已添加，确认后生效。');
    });
    return details('添加一条记忆', form);
  }

  function closeMemory() {
    memoryVersion++;
    memoryBusy = false;
    memoryBody.removeAttribute('aria-busy');
    memoryBody.replaceChildren();
  }

  async function recordFeedback(message, target, signal, refresh) {
    const feedback = message.result.feedback;
    const sent = message.feedbackState ??= new Map();
    if (sent.has(target.id)) return;
    sent.set(target.id, {pending: true});
    refresh?.();
    const version = sessionVersion;
    try {
      const result = await request('/personal/feedback', {turn_id: feedback.turn_id, target_id: target.id, signal}, 'POST');
      if (version !== sessionVersion) return;
      sent.set(target.id, result);
      if (result.memory_proposal) toast('待确认的记忆已放到个人记忆。');
    } catch (error) {
      sent.delete(target.id);
      if (version === sessionVersion) toast(error.message);
    } finally {
      if (version === sessionVersion) refresh?.();
    }
  }

  function appendFeedback(parent, message, kind, objectId) {
    const target = message.result?.feedback?.targets?.find(item => item.kind === kind
      && (objectId === undefined || item.object_id === objectId));
    if (!target) return;
    const group = el('div', '', 'feature-actions feedback-actions');
    function refresh() {
      group.replaceChildren();
      const saved = message.feedbackState?.get(target.id);
      if (saved?.pending) {
        group.append(el('span', '正在保存…', 'feature-note'));
        return;
      }
      if (saved) {
        group.append(el('span', saved.duplicate ? '已收到过这条反馈' : '反馈已记录', 'feature-note'));
        if (saved.memory_proposal) group.append(button('查看待确认记忆', () => openMemory(saved.memory_proposal.id)));
        return;
      }
      if (kind === 'draft') group.append(el('span', '评价原草稿', 'feature-note'));
      for (const signal of target.signals) {
        if (feedbackLabels[signal]) group.append(button(feedbackLabels[signal], () => recordFeedback(message, target, signal, refresh)));
      }
    }
    refresh();
    parent.append(group);
  }

  function appendTurnPreferences(parent, message) {
    const result = message.result;
    const support = result?.personalization?.support;
    if (support) parent.append(el('p', (rankingReasons[support.basis] || '支持方式') + ' · ' + preferences[support.value], 'feature-note'));
    if (result?.personalization?.notes?.length) {
      const list = el('ul');
      for (const item of result.personalization.notes) {
        const row = el('li');
        row.append(el('p', kinds[item.kind] + ' · ' + item.value), el('small', '依据 · ' + item.evidence));
        list.append(row);
      }
      parent.append(details('查看适用的个人记忆', list));
    }
    appendFeedback(parent, message, 'support');
  }

  async function exportAccount() {
    if (!confirm('导出文件会包含个人记忆及反馈，请妥善保存。继续导出？')) return;
    const version = sessionVersion;
    try {
      const data = await request('/account/export', undefined, 'GET');
      if (version !== sessionVersion) return;
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}));
      const link = el('a');
      link.href = url;
      link.download = 'kinvoice-account.json';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      if (version === sessionVersion) toast(error.message);
    }
  }

  $('open-rehearsal').addEventListener('click', openRehearsal);
  $('close-rehearsal').addEventListener('click', leaveRehearsal);
  rehearsal.addEventListener('cancel', event => { event.preventDefault(); leaveRehearsal(); });
  $('open-memory').addEventListener('click', () => openMemory());
  memory.addEventListener('close', closeMemory);
  return {
    appendFeedback, appendTurnPreferences, exportAccount, openRehearsal,
    recordUnderstanding(message) {
      const target = message.result?.feedback?.targets?.find(item => item.kind === 'understanding');
      if (target) recordFeedback(message, target, 'misunderstood');
    },
    reset() {
      sessionVersion++;
      rehearsal.close();
      rehearsalState = null;
      rehearsalRequest = null;
      pauseOnClose = false;
      rehearsalBody.replaceChildren();
      rehearsalBody.removeAttribute('aria-busy');
      memory.close();
      closeMemory();
    },
  };
}
