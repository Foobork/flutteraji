import 'dart:io';
import 'dart:typed_data';
import 'package:flutteraji/chaturaji/board.dart';
import 'package:flutteraji/chaturaji/nnue.dart';
import 'package:test/test.dart';

void main() {
  test('Pure Dart NNUE inference matches C++ on start position', () {
    final model = NNUEModel();
    final file = File('nnue/checkpoints/gen4.nnue');
    expect(file.existsSync(), isTrue);

    final bytes = file.readAsBytesSync();
    expect(model.loadFromBytes(bytes), isTrue);

    final board = Board();
    board.load(startPosition);

    final probs = model.evaluateColors(board);
    print('Dart NNUE Start Position: $probs');

    // C++ output was: [0.266882, 0.239560, 0.257705, 0.235854]
    expect(probs[red], closeTo(0.26688, 0.001));
    expect(probs[blue], closeTo(0.23956, 0.001));
    expect(probs[yellow], closeTo(0.25770, 0.001));
    expect(probs[green], closeTo(0.23585, 0.001));
  });

  test('Pure Dart NNUE inference matches C++ on start position for Gen 8', () {
    final model = NNUEModel();
    final file = File('nnue/checkpoints/gen8.nnue');
    expect(file.existsSync(), isTrue);

    final bytes = file.readAsBytesSync();
    expect(model.loadFromBytes(bytes), isTrue);

    final board = Board();
    board.load(startPosition);

    final probs = model.evaluateColors(board);
    print('Dart Gen 8 Start Position: $probs');

    // C++ output: [0.266084, 0.247301, 0.248738, 0.237878]
    expect(probs[red], closeTo(0.26608, 0.001));
    expect(probs[blue], closeTo(0.24730, 0.001));
    expect(probs[yellow], closeTo(0.24874, 0.001));
    expect(probs[green], closeTo(0.23788, 0.001));
  });

  test('Pure Dart NNUE inference matches C++ on start position for Gen 9 (hidden=64)', () {
    final model = NNUEModel();
    final file = File('nnue/checkpoints/gen9.nnue');
    expect(file.existsSync(), isTrue);

    final bytes = file.readAsBytesSync();
    expect(model.loadFromBytes(bytes), isTrue);
    expect(model.hiddenSize, equals(64));

    final board = Board();
    board.load(startPosition);

    final probs = model.evaluateColors(board);
    print('Dart Gen 9 Start Position: $probs');

    // C++ output: [0.271310, 0.240018, 0.241300, 0.247372]
    expect(probs[red], closeTo(0.27131, 0.001));
    expect(probs[blue], closeTo(0.24002, 0.001));
    expect(probs[yellow], closeTo(0.24130, 0.001));
    expect(probs[green], closeTo(0.24737, 0.001));
  });
}
