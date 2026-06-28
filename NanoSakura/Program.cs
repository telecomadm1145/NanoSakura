NanoSakura.NanoSakuraTranslator trans = new("model", "tokenizer.json");
Enumerable.Range(0, int.MaxValue)
    .Select(x => x == 0 ? null : trans)
    .Select(x => Console.Out.WriteLineAsync(x == null ? "输入日语句子，模型会输出中文翻译。" : (x.Translate(Console.ReadLine()) ?? throw new Exception("No console input"))))
    .First(x => false);