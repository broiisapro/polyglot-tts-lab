/* Just enough of a browser to run the rating page's own script under node. */
function makeBrowser(stored) {
  const state = { focused: null, downloads: [], listeners: {} };

  class Node {
    constructor(tag) {
      this.tagName = tag;
      this.children = [];
      this.attributes = {};
      this.listeners = {};
      this.ownText = "";
      this.hidden = false;
      this.disabled = false;
      this.checked = false;
      this.value = "";
      this.paused = true;
      const node = this;
      this.classList = {
        toggle(name, on) {
          const names = new Set((node.className || "").split(" ").filter(Boolean));
          if (on) names.add(name);
          else names.delete(name);
          node.className = [...names].join(" ");
        },
      };
    }
    get textContent() {
      return this.ownText + this.children.map((child) => child.textContent).join("");
    }
    set textContent(text) {
      this.ownText = String(text);
      this.children = [];
    }
    setAttribute(name, value) {
      this.attributes[name] = String(value);
    }
    getAttribute(name) {
      return name in this.attributes ? this.attributes[name] : null;
    }
    appendChild(child) {
      this.children.push(child);
      return child;
    }
    replaceChildren(...children) {
      this.children = children;
    }
    addEventListener(type, handler) {
      (this.listeners[type] = this.listeners[type] || []).push(handler);
    }
    dispatch(type) {
      (this.listeners[type] || []).forEach((handler) => handler({ target: this }));
    }
    all() {
      return this.children.flatMap((child) => [child, ...child.all()]);
    }
    querySelectorAll(tag) {
      return this.all().filter((node) => node.tagName === tag);
    }
    querySelector(tag) {
      return this.querySelectorAll(tag)[0] || null;
    }
    focus() {
      state.focused = this;
    }
    scrollIntoView() {}
    pause() {
      this.paused = true;
    }
    remove() {}
    click() {
      if (this.tagName === "a") state.downloads.push(this.download);
      else this.dispatch("click");
    }
  }

  const byId = {};
  const radios = {};
  ["native", "headphones"].forEach((name) => {
    radios[name] = ["yes", "no"].map((value) => {
      const input = new Node("input");
      input.name = name;
      input.value = value;
      return input;
    });
  });

  const document = {
    body: new Node("body"),
    getElementById(id) {
      if (!byId[id]) byId[id] = new Node("div");
      return byId[id];
    },
    createElement: (tag) => new Node(tag),
    createTextNode(text) {
      const node = new Node("#text");
      node.textContent = text;
      return node;
    },
    querySelector(selector) {
      const match = /input\[name="(\w+)"\](:checked|\[value="(\w+)"\])/.exec(selector);
      const [, name, filter, value] = match;
      return (
        radios[name].find((input) =>
          filter === ":checked" ? input.checked : input.value === value
        ) || null
      );
    },
    querySelectorAll: (tag) => document.getElementById("clips").querySelectorAll(tag),
    addEventListener(type, handler) {
      state.listeners[type] = handler;
    },
  };

  const localStorage = {
    getItem: (key) => (key in stored ? stored[key] : null),
    setItem(key, value) {
      stored[key] = String(value);
    },
  };

  const window = { scrollTo() {}, localStorage };
  const URL = { createObjectURL: () => "blob:ratings", revokeObjectURL() {} };
  const Blob = class {};

  return {
    state,
    document,
    window,
    URL,
    Blob,
    byId: (id) => document.getElementById(id),
    clips: () => document.getElementById("clips").children,
    start(raterId, native, headphones) {
      if (raterId !== undefined) document.getElementById("rater-id").value = raterId;
      if (native) radios.native.find((input) => input.value === native).checked = true;
      if (headphones) radios.headphones.find((input) => input.value === headphones).checked = true;
      document.getElementById("start").dispatch("click");
    },
    answers: () =>
      ["native", "headphones"].map(
        (name) => (radios[name].find((input) => input.checked) || {}).value || null
      ),
    score(card, value) {
      const input = card.querySelectorAll("input")[value - 1];
      input.checked = true;
      input.dispatch("change");
    },
  };
}
