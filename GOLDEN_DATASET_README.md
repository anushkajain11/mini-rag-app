# Golden Dataset for RAG Application Evaluation

This directory contains a **golden dataset** with 37 carefully curated test cases for evaluating your RAG application.

## 📁 Files

- **`golden_dataset.json`** - JSON format with structured test cases
- **`golden_dataset.csv`** - CSV format for easy viewing and analysis
- **`evaluate_with_golden_dataset.py`** - Python script to run evaluation
- **`test_cases.txt`** - Original test case descriptions

## 📊 Dataset Overview

The golden dataset contains **37 test cases** covering:

### Categories:
1. **Basic Definitions** (6 cases) - Core concepts like RAG, LLMs, vector databases
2. **Factual Recall** (11 cases) - Specific facts, lists, examples, tools
3. **Conceptual Understanding** (8 cases) - Trade-offs, parameters, importance
4. **Technical Details** (4 cases) - Parameters, metrics, processes
5. **Multi-hop Reasoning** (2 cases) - Connecting multiple concepts
6. **Process Understanding** (1 case) - How systems work
7. **Evaluation Metrics** (4 cases) - Faithfulness, relevancy, accuracy
8. **Out-of-Scope Questions** (5 cases) - Testing hallucination prevention

### Coverage:
- ✅ All 7 articles in your knowledge base
- ✅ Different question types (what, why, how, name, does)
- ✅ Various difficulty levels
- ✅ Edge cases for hallucination detection

## 🚀 Quick Start

### Option 1: Use the Python Script

```bash
# Make sure Ollama is running
ollama serve

# Run the evaluation script
python evaluate_with_golden_dataset.py
```

### Option 2: Use in Jupyter Notebook

```python
import json
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models.gpt_model import CustomChatOpenAI

# Load golden dataset
with open('golden_dataset.json', 'r') as f:
    golden_data = json.load(f)

# Configure Ollama model for DeepEval
model_local = CustomChatOpenAI(
    model_name="gemma2:9b",
    openai_api_key="ollama",
    base_url="http://localhost:11434/v1/",
    temperature=0,
)

# Create test cases
test_cases = []
for entry in golden_data:
    actual_output = rag_chain1.invoke(entry["input"])  # Use your RAG chain
    test_case = LLMTestCase(
        input=entry["input"],
        expected_output=entry["expected_output"],
        actual_output=actual_output
    )
    test_cases.append(test_case)

# Evaluate
metrics = [
    AnswerRelevancyMetric(model=model_local, threshold=0.7),
    FaithfulnessMetric(model=model_local, threshold=0.7)
]
results = evaluate(test_cases=test_cases, metrics=metrics)
```

### Option 3: Load CSV for Analysis

```python
import pandas as pd

# Load as DataFrame
df = pd.read_csv('golden_dataset.csv')

# View by category
print(df['category'].value_counts())

# Filter specific categories
basic_defs = df[df['category'] == 'Basic Definition']
```

## 📋 Dataset Structure

Each test case contains:

```json
{
  "input": "Question to ask the RAG system",
  "expected_output": "The correct answer based on your documents",
  "context": "Source article (e.g., article1.txt)",
  "category": "Type of test case"
}
```

## 🎯 Evaluation Metrics

The dataset is designed to test:

1. **Answer Relevancy** - Does the output answer the question?
2. **Faithfulness** - Is the output grounded in the retrieved context?
3. **Contextual Recall** - Were the right documents retrieved?
4. **Hallucination Detection** - Does the system refuse out-of-scope questions?

## 📈 Expected Results

### Good Performance Indicators:
- ✅ Answer Relevancy Score > 0.7
- ✅ Faithfulness Score > 0.8
- ✅ Out-of-scope questions return "I do not have enough information"
- ✅ Factual answers match expected outputs closely

### Areas to Improve:
- ❌ Low relevancy on multi-hop reasoning questions
- ❌ Hallucinations on out-of-scope questions
- ❌ Missing key facts from expected outputs
- ❌ Including irrelevant information

## 🔧 Customization

### Filter by Category

```python
# Only test basic definitions
test_cases = create_test_cases(
    golden_dataset, 
    rag_chain, 
    filter_category="Basic Definition"
)
```

### Test Different Prompts

```python
# Test with Prompt 1 (Concise)
rag_chain1 = setup_rag_chain(prompt_template=1)
results1 = evaluate_rag(test_cases1, use_ollama=True)

# Test with Prompt 2 (ELI5)
rag_chain2 = setup_rag_chain(prompt_template=2)
results2 = evaluate_rag(test_cases2, use_ollama=True)

# Compare results
```

### Add Your Own Test Cases

```json
{
  "input": "Your question here",
  "expected_output": "Expected answer from your documents",
  "context": "article_name.txt",
  "category": "Your Category"
}
```

## 📊 Sample Analysis

```python
# Analyze results by category
import pandas as pd

results_df = pd.DataFrame([
    {
        'question': tc.input,
        'category': golden_data[i]['category'],
        'relevancy_score': tc.metrics_data['AnswerRelevancyMetric']['score'],
        'faithfulness_score': tc.metrics_data['FaithfulnessMetric']['score']
    }
    for i, tc in enumerate(test_cases)
])

# Group by category
category_performance = results_df.groupby('category').mean()
print(category_performance)
```

## 🎓 Best Practices

1. **Run baseline evaluation** - Test both prompts with the full dataset
2. **Identify weak areas** - Look at categories with low scores
3. **Iterate on prompts** - Adjust based on failure patterns
4. **Test incrementally** - Use category filters for focused testing
5. **Track over time** - Re-run after changes to measure improvement

## 🐛 Troubleshooting

**Issue**: 404 error when running evaluation
- **Solution**: Make sure Ollama is running (`ollama serve`)
- **Alternative**: Try `base_url="http://localhost:11434/"` (without `/v1/`)

**Issue**: Evaluation is too slow
- **Solution**: Filter by category or reduce test cases
- **Alternative**: Use smaller model like `llama3` instead of `gemma2:9b`

**Issue**: Low scores across the board
- **Solution**: Check if retrieval is working (print retrieved context)
- **Alternative**: Adjust chunk size, overlap, or top-k parameters

## 📚 Next Steps

1. Run baseline evaluation with both prompts
2. Analyze results by category
3. Identify patterns in failures
4. Iterate on prompt engineering
5. Experiment with RAG parameters (chunk size, top-k, etc.)
6. Add more test cases for edge cases you discover

---

**Happy Evaluating! 🚀**

