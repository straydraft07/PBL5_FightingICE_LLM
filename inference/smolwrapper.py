class SmolLMWrapper(LLM):
    def __init__(self, model_path, device="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16
        ).to(device).eval()

        self.action_token_ids = torch.tensor([
            self.tokenizer.convert_tokens_to_ids(a) for a in COMMANDABLE_ACTIONS
        ])

    def get_actions(self, prompt: str) -> list[str]:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1]

        action_logits = logits[self.action_token_ids]
        best_idx = torch.argmax(action_logits).item()
        return [COMMANDABLE_ACTIONS[best_idx]]

    def shutdown(self):
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()