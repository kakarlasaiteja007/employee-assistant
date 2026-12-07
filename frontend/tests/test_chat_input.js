const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const path = require("node:path");
const test = require("node:test");

class Element {
    constructor() {
        this.children = [];
        this.hidden = false;
        this.value = "";
    }

    setAttribute(name, value) { this[name] = value; }
    append(...children) { this.children.push(...children); }
    appendChild(child) { this.children.push(child); }
    replaceChildren() { this.children = []; }
    focus() { this.focused = true; }
    querySelector(selector) {
        return selector === "button" ? this.children[0] : null;
    }
}

test("slash suggestions filter live and submit selected commands", async () => {
    const source = await readFile(path.join(__dirname, "..", "chat_input.js"), "utf8");
    const { default: mount } = await import(
        `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`
    );
    const input = new Element();
    const send = new Element();
    const suggestions = new Element();
    const form = new Element();
    form.appendChild(send);
    const parentElement = {
        querySelector(selector) {
            return { form, textarea: input, ".suggestions": suggestions }[selector];
        },
    };
    const submitted = [];
    global.document = { createElement: () => new Element() };
    try {
        mount({
            parentElement,
            data: {
                disabled: false,
                commands: [
                    { name: "/exit", description: "Clear chat" },
                    { name: "/ijp", description: "Find jobs" },
                ],
            },
            setTriggerValue: (key, value) => submitted.push([key, value]),
        });
        assert.equal(suggestions.hidden, true);
        input.value = "/";
        input.oninput();
        assert.equal(suggestions.children.length, 2);
        assert.equal(suggestions.children[0].children[0].textContent, "/exit");
        assert.equal(suggestions.children[0].children[1].textContent, " - Clear chat");
        input.value = "/exi";
        input.oninput();
        assert.equal(suggestions.children.length, 1);
        input.value = "/xyz";
        input.oninput();
        assert.equal(suggestions.hidden, true);
        input.value = "/e";
        input.oninput();
        suggestions.children[0].onclick();
        assert.equal(input.value, "/exit");
        assert.equal(suggestions.hidden, true);
        form.onsubmit({ preventDefault() {} });
        assert.deepEqual(submitted, [["submitted", "/exit"]]);
        assert.equal(input.value, "");
        input.value = "/ij";
        input.oninput();
        assert.equal(suggestions.children.length, 1);
        suggestions.children[0].onclick();
        assert.equal(input.value, "/ijp");
        input.value += " remote roles";
        input.oninput();
        assert.equal(suggestions.hidden, true);
        form.onsubmit({ preventDefault() {} });
        assert.deepEqual(submitted[1], ["submitted", "/ijp remote roles"]);
    } finally {
        delete global.document;
    }
});
