% =========================================================================
% chords.pl - Knowledge base for naming a guitar chord from its notes.
%
% Input : the pitch classes heard (0 = C ... 11 = B) and the bass pitch class.
% Output: ranked candidate chords (root + chord type), each with the notes
%         that match, are missing (only allowed if omittable) or are extra.
%
% Pitch classes are integers; every interval is counted in semitones above
% the candidate root, modulo 12 (octaves do not change a note's role).
% =========================================================================

% --- Note names (sharps; Harte/mir_eval syntax) --------------------------
note_name(0, 'C').   note_name(1, 'C#').  note_name(2, 'D').   note_name(3, 'D#').
note_name(4, 'E').   note_name(5, 'F').   note_name(6, 'F#').  note_name(7, 'G').
note_name(8, 'G#').  note_name(9, 'A').   note_name(10, 'A#'). note_name(11, 'B').

% --- Interval names and Harte scale degrees ------------------------------
% interval(Semitones, HumanName, HarteDegree)
interval(0,  'root',                     '1').
interval(1,  'minor second (flat nine)', 'b2').
interval(2,  'major second (ninth)',     '2').
interval(3,  'minor third',              'b3').
interval(4,  'major third',              '3').
interval(5,  'perfect fourth (eleventh)', '4').
interval(6,  'diminished fifth',         'b5').
interval(7,  'perfect fifth',            '5').
interval(8,  'minor sixth (augmented fifth)', 'b6').
interval(9,  'major sixth',              '6').
interval(10, 'minor seventh',            'b7').
interval(11, 'major seventh',            '7').

% --- Chord types ---------------------------------------------------------
% chord_type(Id, HarteQuality, Intervals, Omittable, Description)
%   Intervals : the chord's notes, in semitones above the root.
%   Omittable : intervals a guitarist commonly leaves out (mostly the fifth)
%               without changing the chord's identity. The root is never
%               omittable, so the root must always be heard.
% Order matters only to break exact ties: simpler, more common chords first.
chord_type(maj,     'maj',     [0,4,7],        [7],     'major triad').
chord_type(min,     'min',     [0,3,7],        [7],     'minor triad').
chord_type(dom7,    '7',       [0,4,7,10],     [7],     'dominant seventh').
chord_type(maj7,    'maj7',    [0,4,7,11],     [7],     'major seventh').
chord_type(min7,    'min7',    [0,3,7,10],     [7],     'minor seventh').
chord_type(power,   '5',       [0,7],          [],      'power chord (root and fifth)').
chord_type(sus2,    'sus2',    [0,2,7],        [],      'suspended second').
chord_type(sus4,    'sus4',    [0,5,7],        [],      'suspended fourth').
chord_type(maj6,    'maj6',    [0,4,7,9],      [7],     'major sixth').
chord_type(min6,    'min6',    [0,3,7,9],      [7],     'minor sixth').
chord_type(add9,    'maj(9)',  [0,2,4,7],      [7],     'major add nine').
chord_type(madd9,   'min(9)',  [0,2,3,7],      [7],     'minor add nine').
chord_type(dom9,    '9',       [0,2,4,7,10],   [7],     'dominant ninth').
chord_type(maj9,    'maj9',    [0,2,4,7,11],   [7],     'major ninth').
chord_type(min9,    'min9',    [0,2,3,7,10],   [7],     'minor ninth').
chord_type(dom11,   '11',      [0,2,4,5,7,10], [2,4,7], 'dominant eleventh').
chord_type(min11,   'min11',   [0,2,3,5,7,10], [2,7],   'minor eleventh').
chord_type(minmaj7, 'minmaj7', [0,3,7,11],     [7],     'minor-major seventh').
chord_type(hdim7,   'hdim7',   [0,3,6,10],     [],      'half-diminished seventh (m7b5)').
chord_type(dim,     'dim',     [0,3,6],        [],      'diminished triad').
chord_type(dim7,    'dim7',    [0,3,6,9],      [],      'diminished seventh').
chord_type(aug,     'aug',     [0,4,8],        [],      'augmented triad').
chord_type(root,    '1',       [0],            [],      'single note (root only)').

% --- Scoring weights -----------------------------------------------------
weight(matched, 2).      % each heard note that belongs to the chord
weight(extra, -3).       % each heard note that does not belong to it
weight(missing, -1).     % each omitted (omittable) chord note
weight(bass_is_root, 2). % the lowest note is the root (root position)

% --- Reasoning -----------------------------------------------------------
% interval_from(+Root, +Note, -Semitones): interval of Note above Root.
interval_from(Root, Note, Semitones) :-
    Semitones is (Note - Root + 12) mod 12.

% relative_intervals(+Root, +Notes, -Intervals): sorted, without duplicates.
relative_intervals(Root, Notes, Intervals) :-
    maplist(interval_from(Root), Notes, Raw),
    sort(Raw, Intervals).

% candidate(+Notes, +Bass, -Root, -Type, -Matched, -Missing, -Extra, -Score)
% A chord is a candidate when its root is heard and every chord note that
% is not heard is omittable. Extra heard notes are allowed but penalised.
candidate(Notes, Bass, Root, Type, Matched, Missing, Extra, Score) :-
    sort(Notes, Heard),
    member(Root, Heard),
    relative_intervals(Root, Heard, Rel),
    chord_type(Type, _, ChordIntervals, Omittable, _),
    subtract(ChordIntervals, Rel, Missing),
    subset(Missing, Omittable),
    intersection(Rel, ChordIntervals, Matched),
    subtract(Rel, ChordIntervals, Extra),
    score(Root, Bass, Matched, Missing, Extra, Score).

score(Root, Bass, Matched, Missing, Extra, Score) :-
    length(Matched, NMatched), length(Missing, NMissing), length(Extra, NExtra),
    weight(matched, WM), weight(missing, WMi), weight(extra, WE), weight(bass_is_root, WB),
    ( Bass =:= Root -> BassBonus = WB ; BassBonus = 0 ),
    Score is WM * NMatched + WMi * NMissing + WE * NExtra + BassBonus.

% harte_label(+Root, +Type, +Bass, -Label): e.g. 'A:maj7' or 'A:maj7/3'.
harte_label(Root, Type, Bass, Label) :-
    note_name(Root, RootName),
    chord_type(Type, Quality, _, _, _),
    (   Bass =:= Root
    ->  atomic_list_concat([RootName, ':', Quality], Label)
    ;   interval_from(Root, Bass, BassInterval),
        interval(BassInterval, _, Degree),
        atomic_list_concat([RootName, ':', Quality, '/', Degree], Label)
    ).
