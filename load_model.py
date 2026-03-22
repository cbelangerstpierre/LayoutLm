from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

print("Downloading LayoutLMv3...")

processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
model = LayoutLMv3ForTokenClassification.from_pretrained("microsoft/layoutlmv3-base")

print("Model loaded successfully")