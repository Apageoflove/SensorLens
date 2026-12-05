"""Browser-state regression for conversion-profile naming without a DOM dependency."""
import shutil
import subprocess
from pathlib import Path

import pytest


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is only needed for frontend syntax/state checks")
def test_inferred_profile_save_does_not_reuse_imported_or_sibling_names():
    source = (Path(__file__).parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    start = source.index("function inferredProfileName")
    end = source.index("// ---------------- 导出到文件夹", start)
    script = r"""
const assert = require('node:assert/strict');
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    value: '', hidden: false, disabled: false, textContent: '', innerHTML: '',
    options: [], selectedIndex: 0,
    appendChild(option) {
      this.options.push(option);
      if (this.value === '') this.value = option.value;
    },
  });
  return elements.get(id);
}
const $ = (id) => element(id);
const document = {createElement: () => ({value: '', textContent: ''})};
const S = {
  inferredProfiles: [], selectedProfile: null, profiles: [{name: 'frame_mapping'}],
  profileMode: 'selected',
  sessionInfo: {index_info: {inferred_formats: [
    {role: 'frames', notes: [], adapter: {tag: 'first'}},
    {role: 'frames', notes: [], adapter: {tag: 'second'}},
  ]}},
};
const status = () => {};
let posted = null;
const api = async (_url, options) => {
  posted = JSON.parse(options.body);
  return {json: async () => ({name: posted.name})};
};
const loadConversionProfiles = async () => { S.profiles.push({name: posted.name}); };
""" + source[start:end] + r"""
(async () => {
  const imported = {name: 'imported_A', description: 'keep me', adapter: {tag: 'imported'}};
  S.selectedProfile = imported;
  refreshProfileForm();
  assert.equal($('#profileName').value, 'imported_A');

  fillInferredProfiles();
  assert.deepEqual(S.inferredProfiles.map((p) => p.name), ['frame_mapping_2', 'frame_mapping_3']);
  assert.equal($('#profileName').value, 'frame_mapping_2');
  assert.equal($('#btnSaveInferred').disabled, false);
  assert.equal($('#btnSaveProfile').disabled, true);

  const first = S.inferredProfiles[0];
  await saveSelectedProfile(first, true);
  assert.equal(posted.name, 'frame_mapping_2');
  assert.equal(posted.adapter.tag, 'first');
  assert.equal(S.selectedProfile, imported);
  assert.equal($('#profileInferred').selectedIndex, 0);
  assert.equal($('#profileInferred').options[0].textContent, 'frame_mapping_2 · 已保存');

  S.profileMode = 'selected';
  refreshProfileForm();
  assert.equal($('#profileName').value, 'imported_A');
  assert.equal($('#profileDescription').value, 'keep me');

  $('#profileInferred').value = '1';
  $('#profileInferred').onchange();
  assert.equal($('#profileName').value, 'frame_mapping_3');
  console.log('profile-state-ok');
})().catch((error) => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([NODE, "-"], input=script.encode("utf-8"), capture_output=True, timeout=30)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    assert result.returncode == 0, stdout + stderr
    assert "profile-state-ok" in stdout
