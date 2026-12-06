"""Browser-state regression using the real conversion-profile load/save functions."""
import shutil
import subprocess
from pathlib import Path

import pytest


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is only needed for frontend syntax/state checks")
def test_profile_load_save_waits_for_names_and_preserves_siblings():
    source = (Path(__file__).parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    start = source.index("async function loadConversionProfiles")
    end = source.index("// ---------------- 导出到文件夹", start)
    script = r"""
const assert = require('node:assert/strict');
const elements = new Map();
class Element {
  constructor() {
    this.value = ''; this.hidden = false; this.disabled = false;
    this.textContent = ''; this.options = []; this.selectedIndex = 0; this.rows = [];
  }
  set innerHTML(text) {
    this.options = []; this.rows = []; this.value = ''; this.selectedIndex = 0;
    const count = (text.match(/class="profile-row"/g) || []).length;
    this.rows = Array.from({length: count}, (_, i) => ({dataset: {i: String(i)}, querySelectorAll() { return []; }}));
  }
  appendChild(option) {
    this.options.push(option);
    if (this.value === '') this.value = option.value;
  }
  querySelectorAll() { return this.rows; }
}
function element(id) {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
}
const $ = (id) => element(id);
const document = {createElement: () => ({value: '', textContent: ''})};
const S = {
  inferredProfiles: [], selectedProfile: null, profiles: [],
  profileMode: 'selected', profileNamesReady: false, profileCandidateSeq: 0,
  sessionInfo: {index_info: {inferred_formats: [
    {role: 'frames', notes: [], adapter: {tag: 'first'}},
    {role: 'frames', notes: [], adapter: {tag: 'second'}},
  ]}},
};
const messages = [];
const status = (message) => messages.push(message);
const storedProfiles = [{name: 'frame_mapping', description: '', profile: {adapter: {tag: 'saved'}}}];
let profilesAvailable = false;
let profileRequestId = 0;
let profileLoadFailed = false;
let posted = null, failGet = false, deferredGet = null, deferredPost = null;
const api = async (url, options) => {
  if (options?.method === 'POST') {
    posted = JSON.parse(options.body);
    const entry = {name: posted.name, description: posted.description, profile: posted};
    if (posted.create_if_missing) {
      const {create_if_missing: _, ...draft} = posted;
      entry.profile = draft;
      if (storedProfiles.some((p) => p.name === posted.name)) throw new Error('同名转换配置已存在；请重新读取名称并更换名称后重试');
    }
    const existing = storedProfiles.findIndex((p) => p.name === posted.name);
    if (existing >= 0) storedProfiles[existing] = entry;
    else storedProfiles.push(entry);
    if (deferredPost) await deferredPost;
    return {json: async () => ({name: posted.name})};
  }
  if (failGet) throw new Error('GET failed');
  if (deferredGet) await deferredGet;
  return {json: async () => ({profiles: JSON.parse(JSON.stringify(storedProfiles))})};
};
const esc = (s) => String(s);
""" + source[start:end] + r"""
(async () => {
  let finishProfiles;
  deferredGet = new Promise((resolve) => { finishProfiles = resolve; });
  const initial = loadConversionProfiles();
  fillInferredProfiles();
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), []);
  assert.equal($('#btnSaveInferred').disabled, true);
  assert.equal($('#profileInferredRow').hidden, true);
  assert.equal($('#profileInfo').textContent.includes('正在读取'), true);
  assert.equal(await saveSelectedProfile({name: 'frame_mapping', adapter: {tag: 'raced'}}, true), undefined);
  assert.equal(posted, null);

  finishProfiles();
  await initial;
  assert.equal(S.profileNamesReady, true);
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), ['frame_mapping_2', 'frame_mapping_3']);
  assert.equal($('#btnSaveInferred').disabled, false);
  assert.equal(storedProfiles.length, 1);

  const first = S.inferredProfiles[0];
  await saveSelectedProfile(first, true);
  assert.equal(posted.name, 'frame_mapping_2');
  assert.equal(posted.create_if_missing, true);
  assert.equal(posted.adapter.tag, 'first');
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), ['frame_mapping_2', 'frame_mapping_3']);
  assert.equal($('#profileInferred').selectedIndex, 0);
  assert.equal($('#profileInferred').options[0].textContent, 'frame_mapping_2 · 已保存');
  assert.equal(storedProfiles.length, 2);

  $('#profileInferred').value = '1';
  $('#profileInferred').onchange();
  assert.equal($('#profileName').value, 'frame_mapping_3');
  await saveSelectedProfile(S.inferredProfiles[1], true);
  assert.equal(posted.name, 'frame_mapping_3');
  assert.equal(posted.adapter.tag, 'second');
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), ['frame_mapping_2', 'frame_mapping_3']);
  assert.equal($('#profileInferred').selectedIndex, 1);
  assert.equal($('#profileInferred').options[1].textContent, 'frame_mapping_3 · 已保存');
  assert.equal(storedProfiles.length, 3);

  // A failed refresh must clear candidates and block inferred saves.
  failGet = true;
  await loadConversionProfiles();
  assert.equal(S.profileNamesReady, false);
  assert.equal(profilesAvailable, false);
  const savedName = posted.name;
  assert.equal(await saveSelectedProfile({name: 'frame_mapping_4', adapter: {tag: 'unverified'}}, true), undefined);
  assert.equal(posted.name, savedName);
  assert.equal(storedProfiles.length, 3);
  assert.equal($('#profileInfo').textContent.includes('读取已保存配置失败'), true);
  assert.equal(S.profileMode, 'inferred');

  // Recovery from an initial GET failure must regenerate candidates from real
  // saved names, never retain a name guessed while the list was unavailable.
  S.profiles = [];
  failGet = true;
  await loadConversionProfiles();
  assert.equal(S.profileNamesReady, false);
  assert.equal(profilesAvailable, false);
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), []);
  assert.equal($('#btnSaveInferred').disabled, true);
  assert.equal($('#profileInfo').textContent.includes('读取已保存配置失败'), true);
  assert.equal(await saveSelectedProfile({name: 'frame_mapping', adapter: {tag: 'guessed'}}, true), undefined);

  failGet = false;
  const imported = {name: 'imported_after_failure', description: '', adapter: {tag: 'imported'}};
  S.selectedProfile = imported;
  S.profileMode = 'selected';
  refreshProfileForm();
  await saveSelectedProfile(imported);
  assert.equal(posted.name, 'imported_after_failure');
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), ['frame_mapping_4', 'frame_mapping_5']);
  assert.equal(S.profileMode, 'selected');
  assert.equal($('#profileInfo').textContent.includes('当前编辑导入'), true);
  assert.equal(storedProfiles.length, 4);

  // Renaming a candidate to its unsaved sibling's name is blocked too.
  $('#profileName').value = 'frame_mapping_5';
  assert.equal(await saveSelectedProfile(S.inferredProfiles[0], true), undefined);
  assert.equal(posted.name, 'imported_after_failure');
  assert.equal(storedProfiles.length, 4);

  // Saving one recovered candidate preserves its sibling's name.
  $('#profileInferred').value = '0';
  $('#profileInferred').onchange();
  await saveSelectedProfile(S.inferredProfiles[0], true);
  assert.equal(posted.name, 'frame_mapping_4');
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), ['frame_mapping_4', 'frame_mapping_5']);
  assert.equal(storedProfiles.length, 5);

  // A sibling candidate must not reuse the saved-name ownership of another.
  const second = S.inferredProfiles[1];
  $('#profileName').value = 'frame_mapping_4';
  assert.equal(await saveSelectedProfile(second, true), undefined);
  assert.equal(posted.name, 'frame_mapping_4');
  assert.equal(storedProfiles.length, 5);
  assert.equal(messages.some((m) => m.includes('名称已存在')), true);

  // An inferred rename to any other saved name is blocked.
  const saved = S.inferredProfiles[0];
  $('#profileName').value = 'frame_mapping';
  await saveSelectedProfile(saved, true);
  assert.equal(posted.name, 'frame_mapping_4');
  assert.equal(storedProfiles.length, 5);
  assert.equal(messages.some((m) => m.includes('名称已存在')), true);

  // A successful POST whose candidate was cleared in flight is still a save,
  // not a TypeError, and must not restore an adapter into a replacement candidate.
  failGet = false;
  await loadConversionProfiles();
  const stale = S.inferredProfiles[0];
  let finishPost;
  deferredPost = new Promise((resolve) => { finishPost = resolve; });
  $('#profileName').value = 'saved_after_clear';
  const pending = saveSelectedProfile(stale, true);
  await new Promise((resolve) => setImmediate(resolve));
  deferredGet = new Promise((resolve) => { finishProfiles = resolve; });
  const clearing = loadConversionProfiles();
  await new Promise((resolve) => setImmediate(resolve));
  finishProfiles();
  await clearing;
  finishPost();
  const clearedResult = await pending;
  deferredPost = null;
  deferredGet = null;
  assert.equal(clearedResult?.name, 'saved_after_clear');
  assert.equal(storedProfiles.length, 6);
  assert.equal(S.inferredProfiles.some((p) => p.name === 'saved_after_clear'), false);
  assert.equal(messages.some((m) => m.includes('保存失败')), false);

  // Stale calls from the original session must not restore its adapter.
  S.sid = 'session-a';
  S.sessionInfo = {index_info: {inferred_formats: [{role: 'frames', notes: [], adapter: {tag: 'A'}}]}};
  fillInferredProfiles();
  const candidateA = S.inferredProfiles[0];
  // Session B will initially infer this same next name while A's POST is pending.
  $('#profileName').value = 'frame_mapping_5';
  deferredPost = new Promise((resolve) => { finishPost = resolve; });
  const pendingA = saveSelectedProfile(candidateA, true);
  await new Promise((resolve) => setImmediate(resolve));
  S.sid = 'session-b';
  S.sessionInfo = {index_info: {inferred_formats: [{role: 'frames', notes: [], adapter: {tag: 'B'}}]}};
  fillInferredProfiles();
  const candidateB = S.inferredProfiles[0];
  const candidateBToken = candidateB.token;
  assert.equal(candidateB.name, 'frame_mapping_5');
  const draftB = {name: 'draft_B_name', description: 'draft B description', adapter: {tag: 'B_draft'}};
  S.selectedProfile = draftB;
  S.profileMode = 'selected';
  refreshProfileForm();
  // Simulate live input events while A's POST is in flight.
  $('#profileName').value = 'draft_B_edited';
  $('#profileName').oninput();
  $('#profileDescription').value = 'draft B edited description';
  $('#profileDescription').oninput();
  finishPost();
  const sessionResult = await pendingA;
  deferredPost = null;
  assert.equal(sessionResult?.name, 'frame_mapping_5');
  assert.equal(S.profileNamesReady, true);
  assert.equal(S.profiles.some((p) => p.name === 'frame_mapping_5'), true);
  assert.equal(S.inferredProfiles[0].token, candidateBToken);
  assert.equal(S.inferredProfiles[0].adapter.tag, 'B');
  // A completed save must invalidate B's colliding inferred name.
  assert.equal(S.inferredProfiles[0].name, 'frame_mapping_6');
  assert.equal(storedProfiles.length, 7);
  assert.equal(messages.some((m) => m.includes('保存失败')), false);
  // Refreshing A's result must not discard B's active imported draft.
  assert.equal(S.profileMode, 'selected');
  assert.equal(S.selectedProfile, draftB);
  assert.equal($('#profileName').value, 'draft_B_edited');
  assert.equal($('#profileDescription').value, 'draft B edited description');
  assert.equal($('#btnSaveProfile').disabled, false);
  assert.equal($('#btnSaveInferred').disabled, true);
  await saveSelectedProfile(S.selectedProfile);
  assert.equal(posted.name, 'draft_B_edited');
  assert.equal(posted.description, 'draft B edited description');
  assert.equal(posted.adapter.tag, 'B_draft');
  assert.equal(storedProfiles.length, 8);

  // Switching back to B's inferred candidate must keep the refreshed safe name.
  S.profileMode = 'inferred';
  $('#profileInferred').value = '0';
  refreshProfileForm();
  assert.equal($('#profileName').value, 'frame_mapping_6');
  assert.equal($('#profileInferred').options[0].textContent.includes('frame_mapping_6'), true);

  // A colliding second inferred candidate cannot overwrite the first save.
  S.profileMode = 'inferred';
  $('#profileInferred').value = '0';
  refreshProfileForm();
  $('#profileName').value = 'draft_B_edited';
  assert.equal(await saveSelectedProfile(S.inferredProfiles[0], true), undefined);
  assert.equal(storedProfiles.filter((p) => p.name === 'draft_B_edited').length, 1);
  assert.equal(storedProfiles.find((p) => p.name === 'draft_B_edited').profile.adapter.tag, 'B_draft');
  assert.equal(messages.some((m) => m.includes('名称已存在')), true);

  // Saving B afterward must not replace the profile A just persisted.
  refreshProfileForm();
  await saveSelectedProfile(S.inferredProfiles[0], true);
  assert.equal(posted.name, 'frame_mapping_6');
  assert.equal(posted.adapter.tag, 'B');
  assert.equal(storedProfiles.length, 9);
  assert.deepEqual(storedProfiles.filter((p) => p.name === 'frame_mapping_5').map((p) => p.profile.adapter.tag), ['A']);

  // Switching sessions during the refresh is handled the same way.
  S.sid = 'session-c';
  S.sessionInfo = {index_info: {inferred_formats: [{role: 'frames', notes: [], adapter: {tag: 'C'}}]}};
  fillInferredProfiles();
  const candidateC = S.inferredProfiles[0];
  $('#profileName').value = 'session_c_saved';
  deferredGet = new Promise((resolve) => { finishProfiles = resolve; });
  const pendingC = saveSelectedProfile(candidateC, true);
  await new Promise((resolve) => setImmediate(resolve));
  S.sid = 'session-d';
  S.sessionInfo = {index_info: {inferred_formats: [{role: 'frames', notes: [], adapter: {tag: 'D'}}]}};
  fillInferredProfiles();
  finishProfiles();
  const refreshResult = await pendingC;
  deferredGet = null;
  assert.equal(refreshResult?.name, 'session_c_saved');
  assert.equal(S.inferredProfiles[0].adapter.tag, 'D');
  assert.equal(S.inferredProfiles[0].name, 'frame_mapping_7');
  assert.equal(S.profileMode, 'inferred');
  assert.equal($('#profileName').value, 'frame_mapping_7');
  assert.equal(storedProfiles.length, 10);
  assert.equal(messages.some((m) => m.includes('保存失败')), false);

  // If B keeps an inferred candidate active, a collision renumber must be
  // reflected in both the candidate and the form, never overwritten by the
  // pre-refresh snapshot. Saving the refreshed candidate must then succeed.
  S.sid = 'session-e';
  S.sessionInfo = {index_info: {inferred_formats: [{role: 'frames', notes: [], adapter: {tag: 'E'}}]}};
  fillInferredProfiles();
  const candidateE = S.inferredProfiles[0];
  $('#profileName').value = 'frame_mapping_7';
  $('#profileName').oninput();
  deferredPost = new Promise((resolve) => { finishPost = resolve; });
  const pendingE = saveSelectedProfile(candidateE, true);
  await new Promise((resolve) => setImmediate(resolve));
  S.sid = 'session-f';
  S.sessionInfo = {index_info: {inferred_formats: [{role: 'frames', notes: [], adapter: {tag: 'F'}}]}};
  fillInferredProfiles();
  const candidateF = S.inferredProfiles[0];
  const candidateFToken = candidateF.token;
  assert.equal(candidateF.name, 'frame_mapping_7');
  finishPost();
  const resultE = await pendingE;
  deferredPost = null;
  assert.equal(resultE?.name, 'frame_mapping_7');
  assert.equal(S.inferredProfiles[0].token, candidateFToken);
  assert.equal(S.inferredProfiles[0].adapter.tag, 'F');
  assert.equal(S.inferredProfiles[0].name, 'frame_mapping_8');
  assert.equal(S.profileMode, 'inferred');
  assert.equal($('#profileName').value, 'frame_mapping_8');
  assert.equal($('#profileInferred').options[0].textContent.includes('frame_mapping_8'), true);
  await saveSelectedProfile(S.inferredProfiles[0], true);
  assert.equal(posted.name, 'frame_mapping_8');
  assert.equal(posted.adapter.tag, 'F');
  assert.equal(storedProfiles.length, 12);
  assert.deepEqual(storedProfiles.filter((p) => p.name === 'frame_mapping_7').map((p) => p.profile.adapter.tag), ['E']);

  console.log('profile-state-ok');
})().catch((error) => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([NODE, "-"], input=script.encode("utf-8"), capture_output=True, timeout=30)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    assert result.returncode == 0, stdout + stderr
    assert "profile-state-ok" in stdout
