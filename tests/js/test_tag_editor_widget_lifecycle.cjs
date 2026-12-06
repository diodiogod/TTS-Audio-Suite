const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../../web/string_multiline_tag_editor.js'), 'utf8');
// Vue Nodes maps "customtext" to its native textarea, so the custom DOM
// editor must keep a distinct widget type.
assert.match(source, /addDOMWidget\("text",\s*"tts_tag_editor"/);
const registration = source.slice(source.indexOf('// Register the widget'));
assert.ok(registration.includes('app.registerExtension'));
let extension;
const additions = [];
vm.runInNewContext(registration, {
    app: { registerExtension(value) { extension = value; } },
    addStringMultilineTagEditorWidget(node, schema) { additions.push({ node, schema }); },
});
async function run() {
    class Node { onNodeCreated() { this.created = true; } }
    await extension.beforeRegisterNodeDef(Node, { name: 'StringMultilineTagEditor', input: { required: { text: ['STRING', { marker: 1 }] } } });
    const unrelated = { name: 'other' };
    const text = { name: 'text' };
    const modern = new Node();
    modern.widgets = [unrelated, text];
    modern.removeWidget = widget => { modern.removed = widget; modern.widgets.splice(modern.widgets.indexOf(widget), 1); };
    modern.onNodeCreated();
    assert.equal(modern.removed, text);
    assert.deepEqual(modern.widgets, [unrelated]);
    assert.equal(modern.created, true);
    assert.equal(additions.at(-1).schema.marker, 1);
    const legacy = new Node();
    legacy.widgets = [unrelated, text];
    legacy.onNodeCreated();
    assert.deepEqual(legacy.widgets, [unrelated]);
    const missing = new Node();
    missing.widgets = [unrelated];
    missing.onNodeCreated();
    assert.deepEqual(missing.widgets, [unrelated]);
    console.log('tag editor widget lifecycle: modern, legacy and missing widget passed');
}
run().catch(error => { console.error(error); process.exitCode = 1; });
