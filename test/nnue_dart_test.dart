import 'dart:io';
import 'dart:typed_data';
import 'package:flutteraji/chaturaji/board.dart';
import 'package:flutteraji/chaturaji/move.dart';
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

  test('Pure Dart NNUE v2 value + policy matches C++ on start position for Gen 10', () {
    final model = NNUEModel();
    final file = File('nnue/checkpoints/gen10.nnue');
    expect(file.existsSync(), isTrue);

    final bytes = file.readAsBytesSync();
    expect(model.loadFromBytes(bytes), isTrue);
    expect(model.hiddenSize, equals(64));
    expect(model.hasPolicy, isTrue);

    final board = Board();
    board.load(startPosition);

    final moves = board.generateMoves().where((m) => m != resignMove).toList();
    final vp = model.evaluateValueAndPolicy(board, moves);
    print('Dart Gen 10 Value: ${vp.value}');

    // C++ output: [0.262691, 0.247338, 0.246600, 0.243371]
    expect(vp.value[0], closeTo(0.26269, 0.001));
    expect(vp.value[1], closeTo(0.24734, 0.001));
    expect(vp.value[2], closeTo(0.24660, 0.001));
    expect(vp.value[3], closeTo(0.24337, 0.001));

    // C++ PolicyNet priors: a2a3=36.66%, b2b3=19.47%, c2c3=16.94%, d2d3=14.77%, d1e2=2.09%
    final priorByCoord = <String, double>{
      for (int i = 0; i < moves.length; i++) moves[i].toCoordinate(): vp.priors[i],
    };
    expect(priorByCoord['a2a3'], closeTo(0.3666, 0.001));
    expect(priorByCoord['b2b3'], closeTo(0.1947, 0.001));
    expect(priorByCoord['c2c3'], closeTo(0.1694, 0.001));
    expect(priorByCoord['d2d3'], closeTo(0.1477, 0.001));
    expect(priorByCoord['d1e2'], closeTo(0.0209, 0.001));
  });

  test('Pure Dart NNUE v2 value + policy matches C++ on start position for Gen 11', () {
    final model = NNUEModel();
    final file = File('nnue/checkpoints/gen11.nnue');
    expect(file.existsSync(), isTrue);

    final bytes = file.readAsBytesSync();
    expect(model.loadFromBytes(bytes), isTrue);
    expect(model.hiddenSize, equals(64));
    expect(model.hasPolicy, isTrue);

    final board = Board();
    board.load(startPosition);

    final moves = board.generateMoves().where((m) => m != resignMove).toList();
    final vp = model.evaluateValueAndPolicy(board, moves);
    print('Dart Gen 11 Value: ${vp.value}');

    // C++ output: [0.260153, 0.252793, 0.252883, 0.234171]
    expect(vp.value[0], closeTo(0.26015, 0.001));
    expect(vp.value[1], closeTo(0.25279, 0.001));
    expect(vp.value[2], closeTo(0.25288, 0.001));
    expect(vp.value[3], closeTo(0.23417, 0.001));

    // C++ PolicyNet priors: c2c3=33.23%, a2a3=28.47%, b2b3=22.34%, d2d3=9.26%, d1e2=1.20%
    final priorByCoord = <String, double>{
      for (int i = 0; i < moves.length; i++) moves[i].toCoordinate(): vp.priors[i],
    };
    expect(priorByCoord['c2c3'], closeTo(0.3323, 0.001));
    expect(priorByCoord['a2a3'], closeTo(0.2847, 0.001));
    expect(priorByCoord['b2b3'], closeTo(0.2234, 0.001));
    expect(priorByCoord['d2d3'], closeTo(0.0926, 0.001));
    expect(priorByCoord['d1e2'], closeTo(0.0120, 0.001));
  });

  test('Pure Dart NNUE v3 value + policy matches C++ on start position for Gen 12', () {
    final model = NNUEModel();
    final file = File('nnue/checkpoints/gen12.nnue');
    expect(file.existsSync(), isTrue);

    final bytes = file.readAsBytesSync();
    expect(model.loadFromBytes(bytes), isTrue);
    expect(model.hiddenSize, equals(128));
    expect(model.denseSize, equals(20));
    expect(model.hasPolicy, isTrue);
    expect(model.hasMovFeats, isTrue);

    final board = Board();
    board.load(startPosition);

    final moves = board.generateMoves().where((m) => m != resignMove).toList();
    final vp = model.evaluateValueAndPolicy(board, moves);
    print('Dart Gen 12 Value: ${vp.value}');

    // C++ output: [0.260363, 0.252431, 0.248284, 0.238923]
    expect(vp.value[0], closeTo(0.26036, 0.001));
    expect(vp.value[1], closeTo(0.25243, 0.001));
    expect(vp.value[2], closeTo(0.24828, 0.001));
    expect(vp.value[3], closeTo(0.23892, 0.001));

    // C++ PolicyNet v3 priors: d2d3=38.22%, c2c3=22.42%, a2a3=18.25%, b2b3=15.76%, b1a3=2.60%
    final priorByCoord = <String, double>{
      for (int i = 0; i < moves.length; i++) moves[i].toCoordinate(): vp.priors[i],
    };
    expect(priorByCoord['d2d3'], closeTo(0.3822, 0.001));
    expect(priorByCoord['c2c3'], closeTo(0.2242, 0.001));
    expect(priorByCoord['a2a3'], closeTo(0.1825, 0.001));
    expect(priorByCoord['b2b3'], closeTo(0.1576, 0.001));
    expect(priorByCoord['b1a3'], closeTo(0.0260, 0.001));
  });
}
