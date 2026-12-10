from datasets import load_dataset

ds = load_dataset("OpenAssistant/oasst2", split="train")
ds = ds.filter(lambda x: x["lang"] in ["es", "en"])
mensajes = {row["message_id"]: row for row in ds}

prohibidos = ["|", "```", "http", "import ", "def ", "{", "}", "___", "---"]

with open("dataset/dataset_entrenamiento.txt", "w", encoding="utf-8") as f:
    # 1. Inyectar saludos básicos repetidos para que los aprenda con prioridad
    saludos = [
        ("hello", "Hello! How can I help you today?"),
        ("hi", "Hi there! What can I do for you?"),
        ("how are you?", "I am doing well, thank you! How can I assist you?"),
        ("hola", "¡Hola! ¿En qué puedo ayudarte hoy?"),
        ("buenos dias", "¡Buenos días! ¿Cómo estás?"),
        ("como estas?", "¡Muy bien, gracias! ¿En qué te puedo ayudar?")
    ]
    for _ in range(150):
        for u, a in saludos:
            f.write(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|endoftext|>\n\n")

    # 2. Agregar conversaciones limpias y cortas de oasst2
    for row in ds:
        if row["role"] == "assistant" and row["parent_id"] in mensajes:
            padre = mensajes[row["parent_id"]]
            if padre["role"] == "prompter":
                p = padre["text"].strip()
                r = row["text"].strip()
                if len(p) + len(r) < 300 and not any(x in p or x in r for x in prohibidos):
                    f.write(f"<|user|>\n{p}\n<|assistant|>\n{r}\n<|endoftext|>\n\n")

print("Archivo dataset_entrenamiento.txt generado con éxito.")