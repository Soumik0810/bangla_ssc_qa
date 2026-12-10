import unittest
from bnqa import insights as I


class Insights(unittest.TestCase):
    def base_manifest(self, init=2.0, final=1.5, skipped=0, used=500):
        return {'initial_validation_loss': init, 'final_validation_loss': final, 'config': {'max_length': 1024},
                'tokenization': {'train_used': used, 'train_skipped_ids': ['x'] * skipped,
                                 'profile': {'tokens_p95': 1400, 'chars_per_token': {'bangla_script': 1.1, 'latin_or_other': 3.9}}},
                'trainable_parameters': 10, 'total_parameters': 1000, 'duration_seconds': 120}

    def test_overfitting_detected_from_epoch_curve(self):
        curve = [{'eval_loss': 2.0, 'epoch': 0}, {'eval_loss': 1.4, 'epoch': 1}, {'eval_loss': 1.5, 'epoch': 2},
                 {'eval_loss': 1.7, 'epoch': 3}, {'eval_loss': 1.4, 'epoch': 3}]
        notes = I.training_takeaways(self.base_manifest(final=1.4), curve)
        self.assertTrue(any('Overfitting' in n and 'epoch 1' in n for n in notes), notes)

    def test_no_false_overfitting_when_improving(self):
        curve = [{'eval_loss': 2.0}, {'eval_loss': 1.8, 'epoch': 1}, {'eval_loss': 1.6, 'epoch': 2}, {'eval_loss': 1.6}]
        self.assertFalse(any('Overfitting' in n for n in I.training_takeaways(self.base_manifest(final=1.6), curve)))

    def test_loss_rise_and_plateau(self):
        self.assertTrue(any('rose' in n for n in I.training_takeaways(self.base_manifest(2.0, 2.3), [])))
        self.assertTrue(any('barely changed' in n for n in I.training_takeaways(self.base_manifest(2.0, 1.995), [])))

    def test_skips_and_tokenizer_cost_reported(self):
        notes = I.training_takeaways(self.base_manifest(skipped=50, used=450), [])
        self.assertTrue(any('50 of 500' in n and '1400' in n for n in notes), notes)
        self.assertTrue(any('3.5× more tokens' in n for n in notes), notes)

    def test_language_drift(self):
        self.assertFalse(I.script_matches('যদি x এর মান কত?', 'The value of x is 2.'))
        self.assertTrue(I.script_matches('যদি x এর মান কত?', 'x এর মান 2।'))
        self.assertTrue(I.script_matches('Find x.', 'x = 2'))
        self.assertIsNone(I.script_matches('2+2', '4'))

    def test_copy_ratio_and_citations(self):
        src = [{'text': 'subtract 3 from both sides then divide by two to get x equals two'}]
        self.assertGreater(I.copy_ratio('subtract 3 from both sides then divide by two to get x', src), .9)
        out = {'answer': 'x = 2 [S1] <final>2</final>', 'sources': src, 'output_tokens': 5, 'tokens_per_second': 5}
        notes = I.inference_takeaways(out, 'Find x', 'rag_raw')
        self.assertTrue(any('[S1]' in n for n in notes)); self.assertTrue(any('Final answer tag: 2' in n for n in notes))

    def test_benchmark_paired_and_winner(self):
        def res(model, mode, vals):
            preds = [{'id': str(i), 'token_f1': v} for i, v in enumerate(vals)]
            return {'model': model, 'mode': mode, 'status': 'completed', 'predictions': preds,
                    'metrics': {'token_f1': sum(vals) / len(vals), 'generation_seconds': 1.0}}
        rep = {'test_ids': list('0123'), 'results': [res('a', 'raw', [.1, .2, .3, .4]), res('a', 'finetuned', [.5, .2, .1, .9])]}
        from bnqa.workflow import comparisons
        rep['comparisons'] = comparisons(rep)
        notes = I.benchmark_takeaways(rep)
        self.assertTrue(notes[0].startswith('Best token F1: a / Fine-tuned'), notes[0])
        self.assertTrue(any('2 better, 1 worse, 1 tied' in n and 'noise' in n for n in notes), notes)

    def test_compare_agreement(self):
        rs = [{'model': 'm', 'mode': 'raw', 'status': 'completed', 'answer': '<final>2</final>', 'generation_seconds': 1},
              {'model': 'm', 'mode': 'rag_raw', 'status': 'completed', 'answer': '<final>2</final>', 'generation_seconds': .5},
              {'model': 'n', 'mode': 'raw', 'status': 'skipped', 'reason': 'no adapter'}]
        notes = I.compare_takeaways(rs, 'x?')
        self.assertIn('2 of 2 answers give final answer "2"', notes[0])
        self.assertTrue(any('Fastest' in n and 'RAG + raw' in n for n in notes))


if __name__ == '__main__':
    unittest.main()
