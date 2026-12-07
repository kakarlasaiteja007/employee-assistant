export default function ({ parentElement, data, setTriggerValue }) {
    const form = parentElement.querySelector("form");
    const input = parentElement.querySelector("textarea");
    const send = form.querySelector("button");
    const suggestions = parentElement.querySelector(".suggestions");
    const commands = data.commands;

    input.disabled = data.disabled;
    send.disabled = data.disabled;

    function updateSuggestions() {
        const value = input.value.toLowerCase();
        const matches = value.startsWith("/")
            ? commands.filter(command => command.name.toLowerCase().startsWith(value))
            : [];
        suggestions.replaceChildren();
        for (const command of matches) {
            const option = document.createElement("button");
            option.type = "button";
            option.setAttribute("role", "option");
            const name = document.createElement("strong");
            name.textContent = command.name;
            const description = document.createElement("span");
            description.textContent = ` - ${command.description}`;
            option.append(name, description);
            option.onclick = () => {
                input.value = command.name;
                suggestions.hidden = true;
                input.focus();
            };
            suggestions.appendChild(option);
        }
        suggestions.hidden = matches.length === 0;
    }

    input.oninput = updateSuggestions;
    input.onkeydown = event => {
        if (event.key === "Escape") {
            suggestions.hidden = true;
        } else if (event.key === "ArrowDown" && !suggestions.hidden) {
            event.preventDefault();
            suggestions.querySelector("button")?.focus();
        } else if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
            event.preventDefault();
            form.requestSubmit();
        }
    };
    form.onsubmit = event => {
        event.preventDefault();
        const value = input.value.trim();
        if (!value || data.disabled) return;
        input.value = "";
        suggestions.hidden = true;
        setTriggerValue("submitted", value);
    };
    updateSuggestions();
}
