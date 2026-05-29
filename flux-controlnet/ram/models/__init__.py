# Import submodules explicitly (e.g. ram.models.ram_lora) to avoid loading legacy
# bert weights code at package init, which can break on newer transformers.
