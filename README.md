# Article drafts from a topic list

Generate a Markdown draft for each topic with an OpenAI chat model. The script builds a topic-specific system prompt, parses an outline with Pydantic and writes each section from its title and bullet points.

## Prepare a first draft

Run from the repository root in a Python 3.11 virtual environment. Install the dependencies with `python -m pip install openai python-dotenv "pydantic>=2,<3"`.

1. Create a local `.env` with `OPENAI_API_KEY`, `MODEL_ADVANCED`, `MODEL_SUMMARIZER`, `TEMPERATURE` and `SUMMARY_MAX_SENTENCES`. Both model settings are read at startup. Choose chat models that accept a temperature value. Use a number such as `0.3` for temperature and an integer such as `3` for the sentence limit.
2. Create `files/topics.txt` with one topic per line. Start with a single topic such as `Choosing a coffee grinder`.
3. Supply the prompt files below in `prompts/`. This folder is intentionally excluded from Git.
4. Run `python main.py`. Open `articles/Choosing_a_coffee_grinder.md` and review the draft. Reusing the same topic can overwrite a previous file.

Each topic can make several paid API calls. Only use text you have permission to send to the provider.

## Starter prompts

The default language setting is `EN`. Copy the example text into the corresponding files. Keep the placeholders in braces so Python can substitute the topic and section details.

| File | Example text |
|---|---|
| `system_prompt_EN.txt` | Write practical articles for first-time buyers. Flag facts that need verification. |
| `system_prompt_generator_EN.txt` | Write a short system instruction for an editor covering {topic}. Return only the instruction. |
| `outline_prompt_EN.txt` | Plan two sections for {topic}. Return only a JSON object with an outline array. Each item must have a title string and a subtopics array of strings. |
| `subtopics_prompt_EN.txt` | Write the body of the section "{section_title}" for an article about {topic}. Cover {bullets}. Omit the heading. |

The default workflow skips the introduction and conclusion. If you enable those in [article_generator.py](article_generator.py), supply `introduction_prompt_EN.txt` and `conclusion_prompt_EN.txt` with the `{topic}` placeholder.
