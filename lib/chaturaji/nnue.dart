import 'dart:math';
import 'dart:typed_data';
import 'board.dart';
import 'move.dart';

class NNUEValuePolicy {
  final List<double> value;
  final List<double> priors;
  NNUEValuePolicy(this.value, this.priors);
}

class NNUEModel {
  static const int featSize = 1408;
  static const int maxBuckets = 4;
  static const int accSize = 256;
  static const int denseSizeV1 = 9;
  static const int denseSizeV3 = 20;
  static const int defaultHiddenSize = 32;
  static const int maxHiddenSize = 256;
  static const int maxValHiddenSize = 256;
  static const int outSize = 4;

  // Policy head dimensions (NNUE format v2/v3/v4)
  static const int polFromSize = 64;
  static const int polPtoSize = 320;
  static const int polTacSize = 16;
  static const int polMovFeats = 10;

  int kingBuckets = 1;
  int denseSize = denseSizeV1;
  int hiddenIn = accSize + denseSizeV1; // 265 or 276
  int hiddenSize = defaultHiddenSize;
  int valHiddenSize = 0;
  bool hasPolicy = false;
  bool hasMovFeats = false;

  static const int aliveOffset = 0;
  static const int deadOffset = 1280;

  static const List<List<int>> relation = [
    [0, 1, 2, 3], // RED active
    [3, 0, 1, 2], // BLUE active
    [2, 3, 0, 1], // YELLOW active
    [1, 2, 3, 0], // GREEN active
  ];

  late Float32List accWeight;
  late Float32List accBias;
  late Float32List hidWeight;
  late Float32List hidBias;
  Float32List? valHidWeight;
  Float32List? valHidBias;
  late Float32List outWeight;
  late Float32List outBias;

  Float32List? polFromWeight;
  Float32List? polFromBias;
  Float32List? polPtoWeight;
  Float32List? polPtoBias;
  Float32List? polTacWeight;
  Float32List? polTacBias;
  Float32List? polMovWeight;
  Float32List? polMovBias;

  bool isLoaded = false;

  bool loadFromBytes(Uint8List bytes) {
    if (bytes.length < 32) return false;
    final byteData = ByteData.sublistView(bytes);

    // Verify magic "CHATNNUE"
    final magic = String.fromCharCodes(bytes.sublist(0, 8));
    if (magic != "CHATNNUE") return false;

    // Read header
    int offset = 8;
    final version = byteData.getUint32(offset, Endian.little);
    offset += 4;
    final fSize = byteData.getUint32(offset, Endian.little);
    offset += 4;
    final aSize = byteData.getUint32(offset, Endian.little);
    offset += 4;
    final dSize = byteData.getUint32(offset, Endian.little);
    offset += 4;
    final hSize = byteData.getUint32(offset, Endian.little);
    offset += 4;
    final oSize = byteData.getUint32(offset, Endian.little);
    offset += 4;

    int vhSize = 0;
    if (version >= 4) {
      if (offset + 4 > bytes.length) return false;
      vhSize = byteData.getUint32(offset, Endian.little);
      offset += 4;
    }

    final validFeat = (fSize == featSize) ||
        (version >= 4 && fSize == featSize * maxBuckets);
    final validDense =
        (dSize == denseSizeV1) || (version >= 3 && dSize == denseSizeV3);
    if ((version < 1 || version > 4) ||
        !validFeat ||
        aSize != accSize ||
        !validDense ||
        oSize != outSize ||
        hSize == 0 ||
        hSize > maxHiddenSize ||
        vhSize > maxValHiddenSize) {
      return false;
    }

    kingBuckets = fSize ~/ featSize;
    denseSize = dSize;
    hiddenIn = accSize + denseSize;
    hiddenSize = hSize;
    valHiddenSize = vhSize;
    hasPolicy = false;
    hasMovFeats = false;

    // Helper to read float32 array
    Float32List readFloatArray(int count) {
      final list = Float32List(count);
      for (int i = 0; i < count; i++) {
        list[i] = byteData.getFloat32(offset, Endian.little);
        offset += 4;
      }
      return list;
    }

    final valIn = valHiddenSize > 0 ? valHiddenSize : hiddenSize;

    accWeight = readFloatArray(fSize * accSize);
    accBias = readFloatArray(accSize);
    hidWeight = readFloatArray(hiddenSize * hiddenIn);
    hidBias = readFloatArray(hiddenSize);
    if (valHiddenSize > 0) {
      valHidWeight = readFloatArray(valHiddenSize * hiddenSize);
      valHidBias = readFloatArray(valHiddenSize);
    } else {
      valHidWeight = null;
      valHidBias = null;
    }
    outWeight = readFloatArray(outSize * valIn);
    outBias = readFloatArray(outSize);

    if (version >= 2) {
      final neededFloats =
          (polFromSize + polPtoSize + polTacSize) * (hiddenSize + 1);
      if (offset + neededFloats * 4 > bytes.length) {
        return false;
      }
      polFromWeight = readFloatArray(polFromSize * hiddenSize);
      polFromBias = readFloatArray(polFromSize);
      polPtoWeight = readFloatArray(polPtoSize * hiddenSize);
      polPtoBias = readFloatArray(polPtoSize);
      polTacWeight = readFloatArray(polTacSize * hiddenSize);
      polTacBias = readFloatArray(polTacSize);
      hasPolicy = true;
    } else {
      polFromWeight = null;
      polFromBias = null;
      polPtoWeight = null;
      polPtoBias = null;
      polTacWeight = null;
      polTacBias = null;
    }

    if (version >= 3) {
      final neededMovFloats = polMovFeats * (hiddenSize + 1);
      if (offset + neededMovFloats * 4 > bytes.length) {
        return false;
      }
      polMovWeight = readFloatArray(polMovFeats * hiddenSize);
      polMovBias = readFloatArray(polMovFeats);
      hasMovFeats = true;
    } else {
      polMovWeight = null;
      polMovBias = null;
    }

    isLoaded = true;
    return true;
  }

  static int canonicalSq(int sq0x88, int active) {
    int r = sq0x88 >> 4;
    int c = sq0x88 & 0x0F;
    int nr, nc;
    switch (active) {
      case 0:
        nr = r;
        nc = c;
        break; // RED
      case 1:
        nr = 7 - c;
        nc = r;
        break; // BLUE
      case 2:
        nr = 7 - r;
        nc = 7 - c;
        break; // YELLOW
      case 3:
        nr = c;
        nc = 7 - r;
        break; // GREEN
      default:
        nr = r;
        nc = c;
        break;
    }
    return nr * 8 + nc;
  }

  static int pieceIdx(int ptype) => (ptype >> 2) - 1;

  static int kingBucket(int kingSq0x88, int active, int numBuckets) {
    if (numBuckets <= 1) return 0;
    if (kingSq0x88 < 0) return 2;
    final csq = canonicalSq(kingSq0x88, active);
    final kr = csq >> 3;
    final kc = csq & 7;
    return ((kr >> 2) << 1) | (kc >> 2);
  }

  static bool _pieceDirectlyAttacksSq(
    Board board,
    int fromSq,
    int toSq,
    int targetSq,
    int pieceType,
    int activeColor,
  ) {
    if (targetSq < 0 || toSq == targetSq) return false;
    if (pieceType == pawn) {
      for (int j = 1; j <= 2; j++) {
        final pos = toSq + pawnOffsets[activeColor][j];
        if ((pos & 0x88) == 0 && pos == targetSq) return true;
      }
      return false;
    }
    if (pieceType == knight) {
      for (final offset in pieceOffsets[knight]!) {
        final pos = toSq + offset;
        if ((pos & 0x88) == 0 && pos == targetSq) return true;
      }
      return false;
    }
    if (pieceType == king) {
      for (final offset in pieceOffsets[king]!) {
        final pos = toSq + offset;
        if ((pos & 0x88) == 0 && pos == targetSq) return true;
      }
      return false;
    }
    // Sliders: rook or bishop
    final r1 = toSq >> 4;
    final c1 = toSq & 7;
    final r2 = targetSq >> 4;
    final c2 = targetSq & 7;
    final dr = r2 - r1;
    final dc = c2 - c1;
    int step = 0;
    if (pieceType == rook) {
      if (dr == 0 && dc != 0) {
        step = dc > 0 ? 1 : -1;
      } else if (dc == 0 && dr != 0) {
        step = dr > 0 ? 16 : -16;
      } else {
        return false;
      }
    } else if (pieceType == bishop) {
      if (dr != 0 && (dr == dc || dr == -dc)) {
        step = (dr > 0 ? 16 : -16) + (dc > 0 ? 1 : -1);
      } else {
        return false;
      }
    } else {
      return false;
    }
    int pos = toSq + step;
    while ((pos & 0x88) == 0) {
      if (pos == targetSq) return true;
      if (pos != fromSq && board.board[pos] != empty) return false;
      pos += step;
    }
    return false;
  }

  /// Evaluates the position and returns [output] probabilities in CANONICAL order:
  /// [self, left, across, right] for the active player.
  List<double> evaluateCanonical(Board board) {
    return evaluateValueAndPolicy(board, const []).value;
  }

  /// Evaluates BOTH canonical value [self, left, across, right] and policy
  /// priors over [moves] in a single hidden-layer pass.
  NNUEValuePolicy evaluateValueAndPolicy(Board board, List<Move> moves) {
    if (!isLoaded) {
      final uniform = moves.isEmpty
          ? <double>[]
          : List<double>.filled(moves.length, 1.0 / moves.length);
      return NNUEValuePolicy([0.25, 0.25, 0.25, 0.25], uniform);
    }

    final int active = board.turn == gameOver ? 0 : board.turn;

    // 1. Accumulator forward pass + board metadata scan
    final int bucketOffset = kingBuckets > 1
        ? kingBucket(board.getKingSquare(active), active, kingBuckets) * featSize
        : 0;
    final acc = Float32List(accSize);
    for (int j = 0; j < accSize; j++) {
      acc[j] = accBias[j];
    }

    final alive = [false, false, false, false];
    final liveMat = [0, 0, 0, 0];
    final kingSq = [-1, -1, -1, -1];
    int deadKings = 0;
    final liveSet = <int>{};

    for (int sq = squaresA8; sq <= squaresH1; sq++) {
      if ((sq & 0x88) != 0) {
        sq += 7;
        continue;
      }
      final piece = board.board[sq];
      if (piece == empty) continue;

      final bool isDead = (piece & dead) != 0;
      final int ptype = piece & pieceMask;
      final int color = piece & colorMask;
      final int canonSq = canonicalSq(sq, active);

      int fi;
      if (!isDead) {
        final int rel = relation[active][color];
        final int pid = pieceIdx(ptype);
        fi = aliveOffset + rel * 5 * 64 + pid * 64 + canonSq;
        liveMat[color] += capturePoints[piece] ?? 0;
        if (ptype == king) {
          alive[color] = true;
          kingSq[color] = sq;
          liveSet.add(color);
        }
      } else {
        final int dc = (ptype == king) ? 1 : 0;
        fi = deadOffset + dc * 64 + canonSq;
        if (ptype == king) {
          deadKings++;
        }
      }

      final int wOffset = (bucketOffset + fi) * accSize;
      for (int j = 0; j < accSize; j++) {
        acc[j] += accWeight[wOffset + j];
      }
    }

    // 2. Clipped ReLU on accumulator + Dense input vector (9 or 20 floats)
    final x = Float32List(hiddenIn);
    for (int j = 0; j < accSize; j++) {
      final v = acc[j];
      x[j] = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
    }

    final enemySet = liveSet.difference({active});
    final mySet = <int>{active};
    bool? myInCheckCache;
    bool getMyInCheck() {
      myInCheckCache ??= (kingSq[active] >= 0) &&
          board.isSquareAttacked(kingSq[active], enemySet);
      return myInCheckCache!;
    }

    if (denseSize == denseSizeV3) {
      final totalLiveMat = liveMat[0] + liveMat[1] + liveMat[2] + liveMat[3];
      for (int c = 0; c < 4; c++) {
        final int ci = relation[active][c];
        x[accSize + ci] = board.points[c] / 25.0;
        x[accSize + 4 + ci] = alive[c] ? 1.0 : 0.0;
        x[accSize + 9 + ci] = liveMat[c] / 20.0;
        int maxOther = -1000000;
        for (int o = 0; o < 4; o++) {
          if (o != c && board.points[o] > maxOther) {
            maxOther = board.points[o];
          }
        }
        double lead = (board.points[c] - maxOther) / 20.0;
        if (lead < -1.0) lead = -1.0;
        if (lead > 1.0) lead = 1.0;
        x[accSize + 13 + ci] = lead;
      }
      x[accSize + 8] = board.ply / 512.0;
      x[accSize + 17] = totalLiveMat / 80.0;
      x[accSize + 18] = deadKings / 3.0;
      x[accSize + 19] = getMyInCheck() ? 1.0 : 0.0;
    } else {
      for (int c = 0; c < 4; c++) {
        final int ci = relation[active][c];
        x[accSize + ci] = board.points[c] / 54.0;
        x[accSize + 4 + ci] = alive[c] ? 1.0 : 0.0;
      }
      x[accSize + 8] = board.ply / 512.0;
    }

    // 3. Hidden layer + Clipped ReLU
    final h = Float32List(hiddenSize);
    for (int i = 0; i < hiddenSize; i++) {
      double sum = hidBias[i];
      final int row = i * hiddenIn;
      for (int j = 0; j < hiddenIn; j++) {
        sum += hidWeight[row + j] * x[j];
      }
      h[i] = sum < 0.0 ? 0.0 : (sum > 1.0 ? 1.0 : sum);
    }

    // 4. Value head (+ optional v4 dedicated 2nd hidden layer) + Softmax
    final logits = Float32List(outSize);
    if (valHiddenSize > 0) {
      final vhW = valHidWeight!;
      final vhB = valHidBias!;
      final vh = Float32List(valHiddenSize);
      for (int i = 0; i < valHiddenSize; i++) {
        double sum = vhB[i];
        final int row = i * hiddenSize;
        for (int j = 0; j < hiddenSize; j++) {
          sum += vhW[row + j] * h[j];
        }
        vh[i] = sum < 0.0 ? 0.0 : (sum > 1.0 ? 1.0 : sum);
      }
      for (int i = 0; i < outSize; i++) {
        double sum = outBias[i];
        final int row = i * valHiddenSize;
        for (int j = 0; j < valHiddenSize; j++) {
          sum += outWeight[row + j] * vh[j];
        }
        logits[i] = sum;
      }
    } else {
      for (int i = 0; i < outSize; i++) {
        double sum = outBias[i];
        final int row = i * hiddenSize;
        for (int j = 0; j < hiddenSize; j++) {
          sum += outWeight[row + j] * h[j];
        }
        logits[i] = sum;
      }
    }

    double maxL = logits[0];
    for (int i = 1; i < outSize; i++) {
      if (logits[i] > maxL) maxL = logits[i];
    }

    final output = List<double>.filled(outSize, 0.0);
    double expSum = 0.0;
    for (int i = 0; i < outSize; i++) {
      output[i] = exp(logits[i] - maxL);
      expSum += output[i];
    }
    for (int i = 0; i < outSize; i++) {
      output[i] /= expSum;
    }

    // 5. Policy head (if v2/v3 model and moves provided)
    if (!hasPolicy || moves.isEmpty) {
      final uniform = moves.isEmpty
          ? <double>[]
          : List<double>.filled(moves.length, 1.0 / moves.length);
      return NNUEValuePolicy(output, uniform);
    }

    final pfW = polFromWeight!;
    final pfB = polFromBias!;
    final ppW = polPtoWeight!;
    final ppB = polPtoBias!;
    final ptW = polTacWeight!;
    final ptB = polTacBias!;

    double dotRow(Float32List w, int rowIdx) {
      final base = rowIdx * hiddenSize;
      double s = 0.0;
      for (int j = 0; j < hiddenSize; j++) {
        s += w[base + j] * h[j];
      }
      return s;
    }

    final movCoeff = Float32List(polMovFeats);
    bool myInCheck = false;
    final srcAtkCache = List<bool>.filled(64, false);
    final srcAtkValid = List<bool>.filled(64, false);
    if (hasMovFeats) {
      final pmW = polMovWeight!;
      final pmB = polMovBias!;
      for (int k = 0; k < polMovFeats; k++) {
        movCoeff[k] = pmB[k] + dotRow(pmW, k);
      }
      myInCheck = getMyInCheck();
    }

    final priors = List<double>.filled(moves.length, 0.0);
    double maxPl = -1e30;
    for (int i = 0; i < moves.length; i++) {
      final m = moves[i];
      if (m.from < 0 || m.to < 0) {
        priors[i] = -20.0;
        if (priors[i] > maxPl) maxPl = priors[i];
        continue;
      }
      final canonFrom = canonicalSq(m.from, active);
      final canonTo = canonicalSq(m.to, active);
      final moving = board.board[m.from];
      final target = board.board[m.to];
      final movingType = moving & pieceMask;
      final pid = pieceIdx(movingType);
      final ptoIdx = pid * 64 + canonTo;

      int capClass = 0;
      if (target != empty) {
        if ((target & dead) == 0) {
          capClass = 1 + pieceIdx(target & pieceMask);
        } else {
          capClass = ((target & pieceMask) == king) ? 7 : 6;
        }
      }
      final isPromo = (pid == 0 && canonTo < 8);
      final tacIdx = capClass + (isPromo ? 8 : 0);

      double movVal = 0.0;
      if (hasMovFeats) {
        final from64 = ((m.from >> 4) << 3) | (m.from & 7);
        if (!srcAtkValid[from64]) {
          srcAtkCache[from64] = board.isSquareAttacked(m.from, enemySet);
          srcAtkValid[from64] = true;
        }
        final srcAtk = srcAtkCache[from64];
        final dstAtk = board.isSquareAttackedExcept(m.to, enemySet, m.from);
        final dstDef = board.isSquareAttackedExcept(m.to, mySet, m.from);
        final atkPts = capturePoints[moving] ?? 0;
        final vicPts = target != empty ? (capturePoints[target] ?? 0) : 0;
        final winTrade = (target != empty) && (!dstAtk || vicPts >= atkPts);
        final loseHang = dstAtk && (vicPts < atkPts);

        final postType = isPromo ? rook : movingType;
        int directChecks = 0;
        for (int c = 0; c < 4; c++) {
          if (c == active || !alive[c]) continue;
          if (_pieceDirectlyAttacksSq(
              board, m.from, m.to, kingSq[c], postType, active)) {
            directChecks++;
          }
        }
        if (directChecks > 3) directChecks = 3;
        final multiCheck = directChecks >= 2;

        int evasionCode = 0;
        if (myInCheck) {
          if (movingType == king && !dstAtk) {
            evasionCode = 2;
          } else if (target != empty) {
            evasionCode = 1;
          }
        }

        movVal = movCoeff[0] * (srcAtk ? 1.0 : 0.0) +
            movCoeff[1] * (dstAtk ? 1.0 : 0.0) +
            movCoeff[2] * (dstDef ? 1.0 : 0.0) +
            movCoeff[3] * (atkPts / 5.0) +
            movCoeff[4] * (vicPts / 5.0) +
            movCoeff[5] * (winTrade ? 1.0 : 0.0) +
            movCoeff[6] * (loseHang ? 1.0 : 0.0) +
            movCoeff[7] * (directChecks / 3.0) +
            movCoeff[8] * (multiCheck ? 1.0 : 0.0) +
            movCoeff[9] * (evasionCode / 2.0);
      }

      final logit = (pfB[canonFrom] + dotRow(pfW, canonFrom)) +
          (ppB[ptoIdx] + dotRow(ppW, ptoIdx)) +
          (ptB[tacIdx] + dotRow(ptW, tacIdx)) +
          movVal;
      priors[i] = logit;
      if (logit > maxPl) maxPl = logit;
    }

    double pSum = 0.0;
    for (int i = 0; i < moves.length; i++) {
      priors[i] = exp(priors[i] - maxPl);
      pSum += priors[i];
    }
    if (pSum <= 0.0) pSum = 1.0;
    for (int i = 0; i < moves.length; i++) {
      priors[i] /= pSum;
    }

    return NNUEValuePolicy(output, priors);
  }

  /// Returns probabilities per player in absolute color order:
  /// [red, blue, yellow, green].
  List<double> evaluateColors(Board board) {
    final canonProbs = evaluateCanonical(board);
    final int active = board.turn == gameOver ? 0 : board.turn;
    final colorProbs = List<double>.filled(4, 0.0);
    for (int c = 0; c < 4; c++) {
      colorProbs[c] = canonProbs[relation[active][c]];
    }
    return colorProbs;
  }
}
