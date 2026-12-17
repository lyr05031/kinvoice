// "你理解错了" prefill and message construction. The prefix is what the
// backend's deterministic correction rules look for, so keep at least one
// trigger phrase when the user edits the template.

export const CORRECTION_TEMPLATE = '你理解错了：我没有生气，只是……';

const TRIGGER = /你理解错了|你误会了|我没有(?:生气|愤怒|难过|害怕|焦虑|委屈)|我不是(?:生气|愤怒|难过|害怕|焦虑|委屈)|我没生气/;

export function isCorrectionMessage(text) {
  return TRIGGER.test(String(text ?? ''));
}

export function correctionPrefill() {
  return CORRECTION_TEMPLATE;
}

export function buildCorrectionMessage(raw) {
  const text = String(raw ?? '').trim();
  if (!text) return '';
  return isCorrectionMessage(text) ? text : `你理解错了：${text}`;
}
