## idio | a minimalistic, materialist framework for language
## (c) Cameron White, 2020-2026
## =======================================================================================

# Import Statements
from IPython.display import display, HTML
from phonetic_manipulation import phonetic_manipulation
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
from collections.abc import Sequence as ABCSequence
from utils.tools import memoized_parameterless_method, contains_subsequence, replace_subsequences, flatten_list
from anytree import Node, RenderTree
from os import listdir, path
from utils.logic import I, VAR_SEQ, Term, Formula, Model, is_property, is_constant
from nltk.sem.logic import Expression as NLTKExpression
from nltk.sem.logic import *
from utils.logic import Expression

# import utils.logic as logic
import pandas as pd
import re
import json
import secrets
import string
import time
import random



# X-SAMPA / IPA Conversion
def to_IPA(xsampa) -> str:
    """Function to return the IPA symbol for an X-SAMPA code as a string.

    Returns:
        A string representing the IPA symbol for an X-sampa code.
    """
    __phon__ = phonetic_manipulation('X-SAMPA')
    
    # Fixes for known issues with `phonetic-manipulation` package:
    
    ## TODO: Fix // workaround to get only the '_j' superscript. phonetic_manipulation package seems to have an issue with this. The letter z is not used in ksingiak.
    if xsampa == '_j':
        ipa = __phon__.to_IPA('z' + xsampa)[-1] 
    
    ## voiced alveolar approximant (English 'r' sound)
    elif xsampa == 'r\\':
        ipa = u'\u0279'
    
    ## R-colored schwa
    elif xsampa == '@`':
        ipa = u'\u025A'

    else:
        ipa = __phon__.to_IPA(xsampa)

    return(ipa)
    

def handle_n_graphs(text: str, n_graphs: list):
    """Splits up a string, keeping any n-graphs together
    
    Ex:
        ( 'r\\il', ['r\\'] )  ->  ['r\\', 'i', 'l']
    """
    
    symbols = []
    i = 0

    while i < len(text):
        matched = False
        ## check for any n-graph (n > 1) starting at the current position
        for n_graph in n_graphs:
            
            ### DEBUG ###
            ## if debug: print(n_graph, text[i:i+len(n_graph)])
            
            if text[i:i+len(n_graph)] == n_graph:
                symbols.append(n_graph)
                i += len(n_graph)
                matched = True
                break

        if not matched:
            ## add the current character if no n-graph is matched
            symbols.append(text[i])
            i += 1
            
    return symbols
    

# Syntactic Operation Basic Types and Signs
_sign = {'iso': ' ', 'agg': ' + '} ## TODO: , add {'S1': ' > '} to ksingiak extension

# Formula syntax patterns
_PHONEMIC_SEQ = re.compile(r'^\s*/[^/]+/\s*->')
_ISOLATIVE_ADDITION = re.compile(r'(\w+)\s+(\w+)\s*->')
_MAPSTO_CATEGORY    = re.compile(r'->\s*\{?([^}]+)\}?\s*$')

# Character value for the null (empty set) symbol    
_NULL_ = u'\u2205'

# Random id string generation
def random_string(length=6):
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))
    
    

class Feature():
    """A categorical feature of a syntactic object, corresponding to its role as a constituent in a syntactic phrase structure. The distinguishing factor in a public object's resultant inclusion in a category (K) following the application of a synthetic rule on a sequence of lower-level public objects. Every category is defined by a set of at least one categorical feature.

    Attributes:
        marker (`str`):                             Short designator of the feature.
        descriptor (`str`):                         Full description of the usage.
        meaning (`Expression | NLTKExpression`):    The semantic value associated with this feature; serves as the head function `x` when composing constituents whose head bears this feature.
    """

    def __init__(self, marker: str, descriptor: str=None, meaning: Union['Expression', 'NLTKExpression']=None):
        """Initializes a `Feature` object.

        Parameters: (same as class attributes)
        """

        # Use provided marker or generate a default like 'PhraseStructure_###'
        self.marker = marker if marker is not None else f"PhraseStructure_{''.join(str(random.randint(0,9)) for _ in range(3))}"
        self.descriptor = descriptor
        self.meaning = meaning

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the syntactic feature.

        Returns:
            The standard string representation of the syntactic feature.
        """

        return(f'<{self.marker}>')

    def __eq__(self, other):
        if isinstance(other, Feature):
            return (self.marker == other.marker and self.descriptor == other.descriptor)
        return False

    def __hash__(self):
        return hash(self.marker)

FeatureSet = Set[Feature]


# # # ===== PUBLIC OBJECTS ===== # # #

class PublicObject:
    """An idealized object which is understood to play a role in some synthetic schema. This includes all signs and syntactic objects.

    Attributes:
        marker (`str`):         Unique symbolic identifier for the object.
        language (`Language`):  The language-conditions under which the object is intuited.

    """

    def __init__(self, marker: str):
        """Initializes a `PublicObject`.

        Parameters:
            marker: Symbolic marker for the object.
        """
        self.marker = marker


    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the object.

        Returns:
            The standard string representation of the object.
        """

        return(f'PublicObject | {self.marker}')


class Sign(PublicObject):
    """A stimulus, some material cause of sensory input which elicits a meaningful update to the mental information-state of an individual. A sign could be, for example, some symbolic expression intended to represent a mathematical or logical construct (x, y, =, etc.). More generally, a sign is understood to be a physical object or event which is recognizeable as possessing some basic, socially-regularized characteristic, i.e. its shape, color, sound, etc. such that it is (ideally) easily identifiable and distinguishable from others, invoking some mental process associated with its significance. The sign may be thought of as the external correlate to which an individual may respond with an update on the  information-state held by the mind.

    Attributes:
        _id (`str`):            Unique identifier for the syntactic object.
        qualisign (`str`):     The manner of presentation in which the sign is displayed.

    Methods:
        (None)

    """

    def __init__(self, id: str=None, qual: str='VERBAL'):
        """Initializes a `Sign` object.

        Attributes:
            _id:            The unique identifier for the `Sign` object
            qualisign:     The quality or mode of presentation that a sign embodies
                {'VERBAL', 'WRITTEN'}, default 'WRITTEN'

        """
        _id = '#' + random_string() if not id else id
        super().__init__(marker=_id)
        self._id = _id

        self.qualisign = qual
        if qual != 'VERBAL':
            if qual in {'WRITTEN'}:
                self.qualisign = qual
            else:
                raise ValueError('Invalid type specification')
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the sign.

        Returns:
            The standard string representation of the sign.
        """
        
        return(f'Sign | ({self.qualisign}) {self._id}')
        

class SpeechAct(Sign):
    """A single instance or occurrence of some verbal sign, meaningful only if it possesses a corresponding update-function on the "shared" information-state of some discourse setting.

    Attributes:
        _id (`str`):            Unique identifier for the utterance (inherited from Sign).

    Methods:
        (None)

    """

    def __init__(self, id: str=None):
        """Initializes a `SpeechAct` object as a verbal Sign.
        """
        super().__init__(id=id, qual='VERBAL')

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the utterance.

        Returns:
            The standard string representation of the utterance.
        """

        return(f'SpeechAct | #{self._id}')
 

# # # ===== ORTHOGRAPHY ===== # # #

   
class Letter(Sign):
    """A symbol representing one or more specific sounds (phonemes) in a language.

    Attributes:
        _id (`int`):                            Unique integer identifier for the letter.
        token (`str`):                          Unique lookup string to easily access a letter from the standard QWERTY keyboard.
        phonemes (`Tuple[Phoneme, ...]`):        The `Phoneme` objects this letter may represent, in order of frequency.
        upper (`str`):                          The uppercase character-form of a letter.
        lower (`str`):                          The lowercase character-form of a letter.

    Methods:
        is_digraph():                           Checks if the letter is a digraph.
        is_trigraph():                          Checks if the letter is a trigraph.
        is_nonstandard():                       Checks if the letter is a non-standard character.


    """

    def __init__(self, _id=None, token: str=None, phonemes=None, upper: str=None, lower: str=None):
        """Initializes a `Letter` object.

        Parameters:
            _id:        Unique integer identifier for the letter.
            token:      Lookup string for the letter (e.g. ``'a'``).
            phonemes:   X-SAMPA string, comma-separated X-SAMPA string, or sequence of X-SAMPA
                        strings / ``Phoneme`` objects representing the sounds this letter may make.
                        The first entry is treated as the primary (default) pronunciation.
            upper:      Comma-separated hex Unicode codepoints for the uppercase form. Defaults to
                        ``token.upper()``.
            lower:      Comma-separated hex Unicode codepoints for the lowercase form. Defaults to
                        ``token.lower()``.
        """
        super().__init__()

        self._id = _id
        if token is None and isinstance(_id, str):
            token = _id
        self.token = token

        if phonemes is None:
            self.phonemes: Tuple[Phoneme, ...] = ()
        elif isinstance(phonemes, str):
            self.phonemes = tuple(Phoneme(x.strip()) for x in phonemes.split(','))
        else:
            self.phonemes = tuple(p if isinstance(p, Phoneme) else Phoneme(p) for p in phonemes)
        
        if upper: ## (certain letters in some languages only possess a lowercase form)
        
            self.unicode_seq_upper = upper.split(',') if isinstance(upper, str) else []
            self.unicode_seq_lower = lower.split(',')
            
            if isinstance(upper, str):
                self.upper = ''.join([chr(int(u, 16)) for u in self.unicode_seq_upper])
            else: 
                self.upper = '' 
        
        else:
            self.upper = token.upper()
            
        
        self.lower = ''.join([chr(int(u, 16)) for u in self.unicode_seq_lower]) if lower else token.lower()
             
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the letter.

        Returns:
            The standard string representation of the letter.
        """
        
        return(f'Letter | {self.upper} {self.lower}')
        
    def is_digraph(self) -> bool:
        """Checks if the letter is a digraph.

        Returns:
            ``True`` if the letter is a digraph, ``False`` otherwise.
        """   
        return(len(self.unicode_seq_lower)==2)
    
    def is_trigraph(self) -> bool:
        """Checks if the letter is a trigraph.

        Returns:
            ``True`` if the letter is a trigraph, ``False`` otherwise.
        """   
        return(len(self.unicode_seq_lower)==3)
        
    def is_nonstandard(self) -> bool:
        """Checks if the letter is a non-standard character, i.e. one such that the lowercase letter form is not the same as its reference string ('å', 'ø', 'ъ', 'ы', 'ь', 'kʼ', 'qʼ', 'tʼ', 'pʼ', 'chʼ').

        Returns:
            ``True`` if the letter is a non-standard character, ``False`` otherwise.
        """   
        return(self.lower != self.ref) 
        
OrthographicSequence = Tuple[Letter]  

SymbolicInventory = Dict[str, Sign]        


# TODO: Abugida, Abjad, etc.
class Alphabet:
    """The working inventory of sounds pronounceable by speakers of a language.

    Attributes:
        data (`pd.DataFrame`):      The phonological inventory datastructure
        letters (`dict[Letter]`):   The set containing all `Letter` objects used in the language

    Methods:
        get():                      Look up a letter of the alphabet based on its reference string.
        show():                     Display the tabular representation of the phonemic inventory.

    """
    
    def __init__(self, data: pd.DataFrame):
        """Initializes an `Alphabet` from an orthographic dataset.

        Parameters:
            data: the dataset of all phonemes used in the language.
        """
        self._data = data
        
        # Create the inventory of `Phoneme` objects, each being accessible by its X-SAMPA code
        self.letters: SymbolicInventory = {}
        for key, row in self._data.iterrows():
            _ref, _sound, _upper, _lower = row.values
            l = Letter(token=_ref, phonemes=_sound, upper=_upper, lower=_lower)
            self.letters[_ref] = l
            self._data.loc[key, 'LetterObject'] = l

        # Reorder data structure columns
        cols = ['Marker', 'SoundXSAMPA', 'UpperCaseUnicode', 'LowerCaseUnicode', 'LetterObject']
        self._data = self._data[cols]
            
    def get(self, ref) -> Letter:
        """Gets the letter designated by a given reference string.

        Returns:
            The `Letter` object associated with a given reference (lookup) string.
        """
        return(self.letters[ref])
        
    def show(self):
        """Display the alphabet as a grid of letter cards, each showing the uppercase
        form, lowercase form, and IPA rendering of every associated sound.

        Display style inspired by the alphabet charts at omniglot.com (Simon Ager).
        """
        from IPython.display import display, HTML

        card_style = (
            'display:inline-flex;flex-direction:column;align-items:center;'
            'padding:5px 8px;margin:2px;min-width:44px;background:transparent;vertical-align:top;'
        )
        cells = []
        for letter in self.letters.values():
            sounds = '[' + '/'.join(p.ipa for p in letter.phonemes) + ']' if letter.phonemes else '—'
            cells.append(
                f'<div style="{card_style}">'
                f'<span style="font-size:20px;font-weight:600;line-height:1.3">'
                f'{letter.upper}&nbsp;{letter.lower}</span>'
                f'<span style="font-size:13px;margin-top:3px;font-family:serif;'
                f'line-height:1.5;text-align:center">{sounds}</span>'
                f'</div>'
            )

        row = lambda sl: (
            '<div style="display:flex;flex-wrap:nowrap;gap:2px;margin-bottom:4px">'
            + ''.join(sl) + '</div>'
        )
        html = (
            '<div style="font-family:sans-serif">'
            + row(cells[:10]) + row(cells[10:20]) + row(cells[20:])
            + '</div>'
        )
        display(HTML(html))
    
    



# # # ===== PHONOLOGY ===== # # #

class Phoneme(SpeechAct):
    """A single contrastive sound unit.

    Attributes:
    
        **See `SpeechAct`.
        
        xsampa (`str`):     Extended Speech Assessment Methods Phonetic Alphabet (X-SAMPA) representation of the phoneme.
        ipa (`str):         International Phonetic Alphabet (IPA) representation of the phoneme.
    
    Methods:
        is_consonant():     Checks if the phoneme is a consonant.
        is_vowel():         Checks if the phoneme is a vowel.

    """
    
    def __init__(self, xsampa: str):
        """Initializes a `Phoneme` object.

        Parameters:
            xsampa: XSAMPA representation of the phoneme.
        """
        super().__init__(id=xsampa)
        self.xsampa = xsampa

        ## drop brackets (if needed)
        if re.search(r'^\[.*\]$', xsampa):
            xsampa = xsampa[1:-1]

        self.ipa = to_IPA(xsampa)
        
        
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the phoneme.

        Returns:
            The standard string representation of the phoneme.
        """
        if self.xsampa == '#':
            return '#'
        return(f'/{self.ipa}/')

    def __eq__(self, other) -> bool:
        if isinstance(other, Phoneme):
            return self.xsampa == other.xsampa
        return False

    def __hash__(self) -> int:
        return hash(self.xsampa)

    def is_consonant(self) -> bool:
        """Checks if the phoneme is a consonant.

        Returns:
            ``True`` if the given string is a consonant, ``False`` otherwise.
        """   
        __phon__ = phonetic_manipulation('X-SAMPA')
        return(self.ipa in __phon__.consonants)
        
    def is_vowel(self) -> bool:
        """Checks if the phoneme is a vowel.

        Returns:
            ``True`` if the given string is a vowel, ``False`` otherwise.
        """   
        __phon__ = phonetic_manipulation('X-SAMPA')
        return(self.ipa in __phon__.vowels)
        
PhonemicSequence = List[Phoneme]


class SyntheticRule:
    """A rule (F) of the form

        α → β

    constituting a mapping from a set of public objects to a set of objects belonging to some category, where α represents a sequence of public objects of length n ≥ 1, and β a single, "larger" public object. Whenever α occurs as a sequence of public objects marked by signs recognized in a language, that occurrence may be replaced by β, indicating a new object marked by a sign which is itself the result of some or another morpho-synthetic operation (and the particular forms which these may assume are manifold, i.e. phonemic construction, agglutinaton, isolative addition, transmigration, etc.)

    Attributes:
        category (`FeatureSet`):    The set of categorical features of the public object produced by the rule.
    """

    def __init__(self, category: FeatureSet):
        self.category = category


class SyntacticObject(PublicObject):
    """A non-primitive Synthetic Object. One which is itself the product of the application of at least 1 synthetic construction operation and is understood to possess some corresponding meaning in a language.

    Defined by a triple of a sign S, a set K of categorical features, and a set F0 of synthetic rules, i.e.

        < S, K, F0 >

    S  = The sign which represents it
    K  = The set of features
    F0 = The set of synthetic rules governing its composition

    Attributes:
        sign (`Sign`):              The sign associated with this syntactic object.
        features (`FeatureSet`):    Non-empty set of categorical features defining the object's syntactic category.
        rules (`Tuple`):              Tuple of synthetic rules that have been applied to produce this object.


    """

    def __init__(self, marker: str, sign: Sign = None, features: FeatureSet = None, rules: Tuple = None):
        super().__init__(marker)
        if features and not all(isinstance(f, Feature) for f in features):
            raise ValueError("features must be a non-empty set of Feature instances.")
        self.features = features
        self.sign = sign
        self.rules: Tuple = tuple(rules) if rules is not None else ()

    @memoized_parameterless_method
    def __repr__(self) -> str:

        """Computes the string representation of the object.

        Returns:
            The standard string representation of the object.
        """

        return(f'SyntacticObject | {self.marker}')

SyntacticChain = List[SyntacticObject] 




# # # ===== MORPHOLOGY / LEXICON ===== # # #

## TODO: Make phonemes a class method. Per Chomsky (1957), morphemes are thought of as an intermediate "level" between sentences and phonemes. Words should have morphemes, morphemes phonemes.
## TODO: Has a Semantic-Conceptual Framework category (ksingiak.py)
## TODO: Has a usage description in a meta-language (EN)
## TODO: Has an orthographical representation in the ksingiak alphabet
## TODO: Has a set of HuggingFace or other similar NLP model tokens involving similar English words
## TODO: Has a concept-spatial vector representation
class LexicalItem(SyntacticObject):
    """A conveyor of intensional-semantic meaning, affording the speakers of a language a certain use-value in context.

    **Note: `LexicalItem` objects do not have their own unique identifier, as two separate syntactic objects consisting of the same morpheme or sequence of morphemes are understood to constitute the same lexical item. The token string and gloss string are thus understood to be the unique identifiers for a lexical item.

    Attributes:

        **See `SyntacticObject`.

        phonemes (`PhonemicSequence`):          Sequence of phonemes constituting the lexical item.
        grammar (`GrammarRule):          Grammar rule corresponding to the lexical item.
        
    
    
    """
    
    def __init__(self, marker: str, features: FeatureSet, token: str = None, sign: Sign = None, phonemes: 'PhonemicSequence' = None):
        """Initializes a `LexicalItem` object from a morphological gloss string or SyntacticChain.
        """
        if token is not None and not token.isascii():
            raise ValueError(f"token must contain only ASCII characters, got {token!r}")
        super().__init__(marker, sign=sign, features=features)
        self.token = token
        self.phonemes: Optional['PhonemicSequence'] = tuple(phonemes) if phonemes is not None else None

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f'LexicalItem | /{self.marker}/'

    def is_word(self) -> bool:
        return isinstance(self, Word)

    def transcribe(self, fmt='IPA') -> str:
        """The standard phonetic transcription of the lexical item.

        Returns:
            The standard transcription string from the sequence of `Phoneme` objects associated with the standard pronunciation of a lexical item.

        """
        if fmt == 'XSAMPA':
            return ''.join([p.xsampa for p in self.phonemes])
        elif fmt == 'IPA':
            return ''.join([p.ipa for p in self.phonemes])
        else:
            raise ValueError(f"Unsupported transcription system specified: {fmt}")
            
LexicalItemSequence = Tuple[LexicalItem]


class Morpheme(LexicalItem):
    """A single coherent and INDIVISIBLE unit of intensional-semantic meaning.

    Attributes: 
    
        **See `LexicalItem`.
        
        gloss_text (`str`):         The example line of the Leipzig gloss of a morpheme.
        gloss_morphemic (`str`):    The morphological line of the Leipzig gloss of a morpheme.

    """
    
    def __init__(self, marker: str, features: FeatureSet, token: str = None, sign: Sign = None, phonemes: 'PhonemicSequence' = None):
        """Initializes a `Morpheme` object from a gloss string or SyntacticChain.
        """
        super().__init__(marker, features, token, sign, phonemes)
        if self.phonemes:
            self.rules = self.rules + (ConstructionRule(phonemes=self.phonemes, category=self.features),)

    @memoized_parameterless_method
    def __repr__(self) -> str:
        if self.phonemes:
            return '/' + ''.join(p.ipa for p in self.phonemes) + '/'
        return f'Morpheme | {self.marker}'


MorphemicSequence = Tuple[Morpheme]  

## TODO: Has an approximate translation in a meta-language (EN)
## TODO: Method to print as string, options to show gloss, pronunciation, and-or translation
## TODO: Has logical content expressible in nth-order predicate logic. Method to translate this to MQSA.
## TODO: Has a concept-spatial vector representation derived from its constituent Morpheme objects.
class Word(LexicalItem):
    """A single coherent (but not necessarily indivisible) unit of intensional-semantic meaning.
    
    Attributes: 
    
        **See `LexicalItem`.
        
        gloss_text (`str`):                 The example line of the Leipzig gloss of a word.
        gloss_morphemic (`str`):            The morphological line of the Leipzig gloss of a word.
        morphemes (`MorphemicSequence`):    The sequence of morphemes constituting the word.
        phonemes (`PhonemicSequence`):      The sequence of phonemes constituting the word.
    
    """
    
    def __init__(self, marker: str, lexical_items: LexicalItemSequence, features: FeatureSet, token: str = None, sign: Sign = None, phonemes: 'PhonemicSequence' = None):
        """Initializes a `Word` object from a gloss string or SyntacticChain.
        """

        if isinstance(lexical_items, Morpheme):
            lexical_items = (lexical_items,)

        assert is_lexical_item_sequence(lexical_items)

        if phonemes is None:
            derived = sum((m.phonemes or () for m in lexical_items), ())
            phonemes = derived or None

        super().__init__(marker, features, token, sign, phonemes)
        self.morphemes = lexical_items
        if self.phonemes:
            self.rules = self.rules + (ConstructionRule(phonemes=self.phonemes, category=self.features, is_word=True),)

    @memoized_parameterless_method
    def __repr__(self) -> str:
        if self.phonemes:
            return '/' + ''.join(p.ipa for p in self.phonemes) + '/'
        return f'Word | {self.marker}'


class PhraseStructure(SyntacticObject):
    """An idealized structure containing the hierarchically ordered syntactic elements of a sentence.

    ---
    See Chomsky, 1957 p. 26--33.

    Attributes:
    
        **See `SyntacticObject`.
        
        chain (`SyntacticChain`):           Ordered sequence of syntactic objects making up the Phrase Structure
        constituents (`SyntacticChain`):    The ordered pair of directly constituent syntactic objects comprising the branches of the structure.
        last_operation (`str` | `callable`): The phonological merge operation applied at construction. Either a string key or a ``(left, right) -> PhonemicSequence`` callable.
        struct (`dict`)                     Hierarchically-ordered structure of syntactic objects
    """
    
    def __init__(self, marker: str, left: SyntacticObject, right: Optional[SyntacticObject] = None, features: FeatureSet = None, last_operation: Union[str, callable] = 'iso', rule: SyntheticRule = None):

        """
        Parameters:
            marker:         Label for the resulting phrase structure.
            left:           Left (or sole) constituent syntactic object.
            right:          Right constituent syntactic object. ``None`` for unary phrase structures.
            features:       Feature set for the head of this structure.
            last_operation: The phonological merge operation. Either a string key (e.g. ``'iso'``) or
                            a callable. For binary structures, the callable receives ``(left, right)``;
                            for unary structures, it receives ``(left,)``. Defaults to ``'iso'``.
            rule:           The `SyntheticRule` that produced this structure. When supplied, it is
                            included in ``self.rules`` alongside the rules of both constituents.
        """

        assert is_syntactic_chain([left] if right is None else [left, right])

        if not features or not all(isinstance(f, Feature) for f in features):
            raise ValueError("features must be a non-empty set of Feature instances.")

        self.marker = marker
        self.sign = None
        self.features = features
        self.last_operation = last_operation
        self.constituents = (left,) if right is None else (left, right)
        self.rules = (rule, left.rules, *([] if right is None else [right.rules])) if rule else (left.rules, *([] if right is None else [right.rules]))

        # TODO: Think about how to handle phonotactic rules i.e. /k/ + /z/ -> /ks/

        # phonemes
        if right is None:
            self.phonemes = left.phonemes or ()
        elif last_operation == 'agg':
            self.phonemes = (left.phonemes or ()) + (right.phonemes or ())
        elif last_operation == 'iso':
            self.phonemes = (left.phonemes or ()) + (Phoneme('#'),) + (right.phonemes or ())  # '#' = word boundary
        elif callable(last_operation):
            self.phonemes = last_operation(left, right)
        else:
            self.phonemes = None

        # linear sequence of syntactic objects (syntactic chain)
        if right is None:
            self.chain: SyntacticChain = (left,) if isinstance(left, LexicalItem) else left.chain
        elif isinstance(left, LexicalItem) and isinstance(right, LexicalItem):
            self.chain: SyntacticChain = (left, right)
        else:
            self.chain: SyntacticChain = tuple(flatten_list([list(s.chain) if isinstance(s, PhraseStructure) else s for s in (left, right)]))


        ## Still needed?
        # # compose the constituents to create the head of the branch-structure
        # S = self.compose(left, right, features=features, operation=syntactic_operation)

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the Phrase Structure.

        Returns:
            The standard string representation of the Phrase Structure.
        """
        
        return(f'PhraseStructure | {self.marker}')

    def tree(self):
        """Returns a nested tuple representing the full constituent hierarchy.

        The first element of each tuple is the `PhraseStructure` node itself.
        Each subsequent element is either a leaf `SyntacticObject` or a
        recursively-expanded tuple for a constituent that is itself a
        `PhraseStructure`.

        Example::

            # PS(PS(Det, CN), Poss) → (outer, (inner, Det, CN), Poss)
            ps.tree()

        Returns:
            tuple: Nested tuple of the full constituent hierarchy.
        """
        def _expand(obj):
            if isinstance(obj, PhraseStructure):
                return (obj,) + tuple(_expand(c) for c in obj.constituents)
            return obj

        return _expand(self)

    def show_tree(self, level='features'):
        """Display the full constituent hierarchy as a tree.

        Parameters:
            level (`str`): Attribute of each `SyntacticObject` to display at each node. Defaults to ``'features'``.
                           Use ``'mixed'`` to show ``.marker`` for `LexicalItem` leaves and ``.features`` for all
                           other nodes.
        """

        def _label(obj):
            if level == 'mixed':
                return str(obj.marker if isinstance(obj, LexicalItem) else obj.features)
            return str(getattr(obj, level))

        def _build(item, parent=None):
            if isinstance(item, tuple):
                node = Node(_label(item[0]), parent=parent)
                for child in item[1:]:
                    _build(child, parent=node)
                return node
            else:
                return Node(_label(item), parent=parent)

        root = _build(self.tree())

        for pre, fill, node in RenderTree(root):
            print(f"{pre}{node.name}")
           

 
# TODO: Has a truth-valuation in a Dynamic Semantic Model
# TODO: Has a logical formula
# TODO: is_grammatical() = do the constituent syntactic objects form a PhraseStructure with "S" (or other designator as specified) as its head Feature?
class SentenceFragment(PhraseStructure):
    """A PhraseStructure representing an incomplete or partial syntactic structure —
    one that does not form a full, grammatically self-contained sentence.

    Produced by default from `SyntaxRule.apply()` and `SyntaxRule.assemble()`.
    """

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f'SentenceFragment | {self.marker}'


class Sentence(PhraseStructure):
    """A PhraseStructure conveying a complete thought in a given language.

    Produced by `SyntaxRule.apply()` and `SyntaxRule.assemble()` when
    ``is_complete_sentence=True`` is passed.
    """

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f'Sentence | {self.marker}'


# # # ===== UPDATE SEMANTICS ===== # # #

## TODO: Identity function
class SemanticMergeError(Exception):
    """Special class of error for semantic operations
    """
    pass
    
class SyntacticMergeError(Exception):
    """Special class of error for syntactic operations
    """
    pass
    

_SEMANTIC_RULE_VAR_INDEX = 0

def eta_reduce(expr: NLTKExpression) -> NLTKExpression:
    """Recursively applies eta-reduction to an NLTK logic expression.

    Reduces ``\\x.F(x)`` to ``F`` at every level of the expression tree, provided
    ``x`` is not free in ``F``. Beta-reduction via ``simplify()`` should be applied
    first; eta-reduction is then applied as a post-pass to eliminate redundant
    lambda abstractions that remain after substitution.

    Parameters:
        expr:   An ``nltk.sem.logic.Expression``.

    Returns:
        The eta-reduced expression.
    """
    if isinstance(expr, LambdaExpression):
        new_term = eta_reduce(expr.term)
        if (isinstance(new_term, ApplicationExpression)
                and isinstance(new_term.argument, AbstractVariableExpression)
                and new_term.argument.variable == expr.variable
                and expr.variable not in new_term.function.free()):
            return eta_reduce(new_term.function)
        return LambdaExpression(expr.variable, new_term)
    elif isinstance(expr, ApplicationExpression):
        return ApplicationExpression(eta_reduce(expr.function), eta_reduce(expr.argument))
    elif isinstance(expr, NegatedExpression):
        return expr.__class__(eta_reduce(expr.term))
    elif isinstance(expr, BinaryExpression):
        return expr.__class__(eta_reduce(expr.first), eta_reduce(expr.second))
    elif isinstance(expr, QuantifiedExpression):
        return expr.__class__(expr.variable, eta_reduce(expr.term))
    else:
        return expr


class SemanticRule:
    """A lambda-function describing the application of one expression on another.

    `G0` and `G1` are the pre-defined combinators, encoding the two canonical argument
    orders (`x(y)(z)` and `x(z)(y)`) used during syntactic merge.
    Custom `SemanticRule` objects may be defined freely for any other semantic operation.

    Attributes:
        marker (`str`):     Unique identifier for the rule.
        expression (`str`): Encodes the logic-functional application order.

    Methods:
        apply():            Applies the rule to specified inputs.
    """

    def __init__(self, marker: str, expression: Union[str, NLTKExpression]):
        """Initializes a `SemanticRule` object from specified input parameters.

        Parameters:
            marker:     Unique identifier string. `'G0'` and `'G1'` are reserved for the
                        pre-defined combinators; any other marker defines a custom rule.
            expression: NLTK logic string or already-parsed `NLTKExpression`.
        """
        self.marker = marker

        if isinstance(expression, str):
            # replace x0/y0/z0 with xN/yN/zN, where N increments each time a SemanticRule
            # is created. This uses a module-level counter to keep a running in-memory count
            global _SEMANTIC_RULE_VAR_INDEX
            _SEMANTIC_RULE_VAR_INDEX += 1
            expression = re.sub(r'([xyz])0', lambda m: f"{m.group(1)}{_SEMANTIC_RULE_VAR_INDEX}", expression)
            self.expression = NLTKExpression.fromstring(expression)
        else:
            self.expression = expression
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        
        return(f"SemanticRule | {self.expression}")

    def apply(self, y: Union[Expression, NLTKExpression], z: Union[Expression, NLTKExpression] = I):
        """Applies the `SemanticRule` expression to its arguments in the order encoded.

            G0(x).apply(y, z)   →   x(y)(z)
            G1(x).apply(y, z)   →   x(z)(y)

        `G` (`G0`/`G1`) is the combinator, determining the argument order in which the head function is applied to the constituent arguments. `x` is the head function — the semantic entry of the structural head, drawn from the idiolect. The applied combinator `G(x)` is stored as `GrammarRule.semantic_rule` and represents the composed semantic rule for a specific grammatical construction.
        
        **Current implementation only supports `nltk.sem.logic.Expression` objects. Future release to include Python-native callable operating on `idio.utils.logic.Expression` objects.

        Parameters:
            y:      The first constituent element argument — an `Expression` or `nltk.sem.logic.Expression`.
            z:      The second constituent element argument. Defaults to the identity function `I`,
                    allowing unary semantic rules to be applied with a single constituent.

        Returns:
            The result of applying the `SemanticRule` expression to its arguments in the order encoded.
        """
        #debug
        # print(self.expression, y, z)
        if isinstance(self.expression, NLTKExpression):
            z_expr = NLTKExpression.fromstring(r'\A . A') if z is I else z
            return ApplicationExpression(
                ApplicationExpression(self.expression, y), z_expr).simplify()
        elif callable(self.expression): #TODO: Handle callables
            pass
        else:
            raise SemanticMergeError(f"Arguments must be callable or NLTKExpression, got {type(x).__name__}")

    def assemble(self, seq: list, window: int = 2):
        """Applies the rule to the first matching window in a sequence of semantic expressions.

        Scans left-to-right with a sliding window of the given width, stops at the first position
        where ``apply()`` succeeds, collapses that window in-place, and returns.

        Parameters:
            seq:        Sequence of `Expression` or `NLTKExpression` semantic values.
            window:     Sliding window width — 1 for unary rules, 2 for binary. Defaults to 2.

        Returns:
            The collapsed expression if the sequence reduced to a single value, otherwise a tuple of
            remaining values.
        """
        input_list = list(seq)
        i = 0
        while i <= len(input_list) - window:
            try:
                result = self.apply(*input_list[i:i + window])
                input_list[i:i + window] = [result]
                break
            except SemanticMergeError:
                i += 1
        return input_list[0] if len(input_list) == 1 else tuple(input_list)


# Semantic rules are pre-defined: the two canonical argument orders for syntactic merge.
# (Built on nltk.sem.logic.Expression by default)
G0 = SemanticRule(marker='G0', expression='\A B . A(B)')
G1 = SemanticRule(marker='G1', expression='\A B C . ((A(C))(B))')


class SyntaxRule(SyntheticRule):
    """A rule governing the production of a SyntacticObject from two constituent SyntacticObjects. Syntax encapsulates the set of syntactic rules which operate on idealized syntactic objects and recursively generate a Phrase Structure corresponding to a grammatically correct sentence. The (more-or-less) objective component of language which is conditioned by common convention and mutual intelligibility.

    If x and y are two syntactic objects, as may constitute the constituents of a basic branched syntactic phrase structure, we may define a rule F_STX such that:
    
        λx λy . MERGE(x,y)
    
    where MERGE indicates the linguistic merge-operation. See Chomsky (1995).

    A pair of syntactic objects x, y meets the rule criteria for a syntactic rule F_STX if and only if ALL of the required features are contained in the features of the constituents, i.e.
    
        F_STX(x, y) is defined ⟺ K₁(x) ∧ K₂(y)
    
    where K₁(x) is taken to mean that x is in the category of objects with features exactly equal to K₁, and likewise for y and K₂(y), respectively.

    Attributes:
        constituents (list[`tuple`]):       The syntactic feature(s) of the constituents in the application of the syntactic rule.
        head (`tuple`):                     The syntactic feature(s) of the head in the application of the syntactic rule.
        formula (`str`):                    The string formula for the rule.
        marker (`str`):                     Short code for the rule.
        operation (`str`):                  The form taken on by the merge operation in the application of the syntactic rule.
        
    Methods:
        merge():                        Applies the syntactic rule upon its constituents.
    """

    def __init__(self, marker: str, formula: str, constituents: tuple, head: Union[Feature, 'FeatureSet'], operation: Union[str, callable] = None, is_clause: bool = False):
        """Initializes a `SyntaxRule` object from specified input parameters.

        Parameters:
            marker:         Short-form symbolic marker specifying the shorthand name of the rule
            formula:        Specifies the syntactic operation and constituents.
                            If ``operation`` is not supplied, it is derived from the formula:
                            ``'+'`` between constituents implies ``'agg'``; a space implies ``'iso'``.
            is_clause:    If ``True``, ``apply()`` and ``assemble()`` produce `Sentence` objects
                            instead of `SentenceFragment`. Default ``False``.
        """
        super().__init__(head if isinstance(head, set) else {head})
        self.marker = marker
        _T = r'(?:\w+|\{[^}]+\})'   # token: plain name or set notation {A, B}
        if operation is not None:
            self.operation = operation
        elif re.fullmatch(rf'{_T} \+ {_T} -> {_T}', formula):
            self.operation = 'agg'                  # agglutination
        elif re.fullmatch(rf'{_T} {_T} -> {_T}', formula):
            self.operation = 'iso'                  # isolative addition
        elif re.fullmatch(rf'{_T} -> {_T}', formula):
            self.operation = I                      # identity
        else:
            raise ValueError(f"Cannot derive operation from formula {formula!r}. Expected 'A -> B' (unary), 'A B -> C' (iso), or 'A + B -> C' (agg).")
        self.constituents = constituents
        self.head = head
        self.formula = formula
        self.is_clause = is_clause
        
       
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the syntactic rule.

        Returns:
            The standard string representation of the syntactic rule.
        """
        return(f"SyntaxRule | {self.formula.replace('->', '→')}")
        
        

    def apply(self, *args: Union[SyntacticObject, SyntacticChain], marker: str = None, strict: bool = False) -> SyntacticObject:
        """Attempts a single merge of one or two `SyntacticObject`s.

        For binary rules (``len(constituents) == 2``), checks whether x and y satisfy the rule's
        constituent feature requirements and returns a `SentenceFragment` on success (or a `Sentence`
        if the rule was constructed with ``is_clause=True``).

        For unary rules (``len(constituents) == 1``), checks whether x satisfies the single
        constituent requirement and returns ``self.operation(x)`` on success.

        In both cases, returns the unaltered input as a tuple on mismatch (or raises if strict=True).
        For applying a rule repeatedly across a longer chain, use `assemble()`.

        May be called with a SyntacticChain or individual positional arguments:

            rule.apply([x, y])   # binary
            rule.apply(x, y)     # binary
            rule.apply(x)        # unary

        Example:
            F0.apply(_a, _man)   # Det + CN → SentenceFragment
            Fs.apply(_a, _man)   # Det + CN → Sentence  (Fs constructed with is_clause=True)
            F2.apply(_knife)     # CN → operation(_knife)

        Parameters:
            *args:   A single `SyntacticChain` (list, tuple, etc.), or one or two `SyntacticObject` instances.
            marker:  Optional label for the resulting phrase structure (binary rules only).
            strict:  If ``True``, raises a `SyntacticMergeError` when constituents do not match the rule criteria.
                     If ``False``, returns the unaltered input sequence instead.

        Returns:
            A `SentenceFragment` or `Sentence` (binary), the result of ``operation(x)`` (unary), or the unaltered
            input as a tuple if strict=False and features do not match.
        """
        # normalise into a SyntacticChain of length 1 or 2
        if len(args) == 1 and isinstance(args[0], ABCSequence):
            seq: SyntacticChain = list(args[0])
        else:
            seq: SyntacticChain = list(args)

        if len(seq) == 1:
            x, y = seq[0], None
        elif len(seq) == 2:
            x, y = seq
        else:
            raise SyntacticMergeError("Must specify a sequence of length 1 or 2")

        xi_1 = self.constituents[0] if isinstance(self.constituents[0], set) else {self.constituents[0]}
        head_features = self.head if isinstance(self.head, set) else {self.head}

        ## check x against the first (and possibly only) constituent requirement
        x_match = len(set(x.features).intersection(xi_1)) == len(xi_1)

        if len(self.constituents) == 1:
            ## unary rule: only x is evaluated; wraps x in a SentenceFragment (or Sentence) with the head feature
            if x_match:
                if callable(self.operation) and self.operation != I:
                    # user-defined lambda: it defines the output type directly (Word, Morpheme, etc.)
                    # I is excluded — it is the built-in identity sentinel for standard unary rules and
                    # must fall through to the PhraseStructure path so head_features are applied correctly
                    return self.operation(x)
                cls = Sentence if self.is_clause else SentenceFragment
                return cls(marker if marker is not None else f"#{random_string()}", x, None, head_features, self.operation, rule=self)
            else:
                if strict:
                    raise SyntacticMergeError("Constituent does not match the syntactic features necessary to apply this rule!")
                else:
                    return tuple(seq)

        else:
            ## binary rule: check y against the second constituent requirement
            xi_2 = self.constituents[1] if isinstance(self.constituents[1], set) else {self.constituents[1]}
            y_match = y is not None and len(set(y.features).intersection(xi_2)) == len(xi_2)

            if x_match and y_match:
                if callable(self.operation) and self.operation != I:
                    return self.operation(x, y)  # lambda defines the output type (Word, Morpheme, etc.): don't automatically wrap in PhraseStructure
                cls = Sentence if self.is_clause else SentenceFragment
                return cls(marker if marker is not None else f"#{random_string()}", x, y, head_features, self.operation, rule=self)
            else:
                if strict:
                    raise SyntacticMergeError("Constituents do not match the syntactic features necessary to apply this rule!")
                else:
                    return tuple(seq)
                
    def assemble(self, seq: SyntacticChain, marker: str=None, first_instance_only: bool=False) -> SyntacticChain:
        """Folds the rule across an arbitrarily long `SyntacticChain`, replacing every matching element or pair.

        For unary rules (``len(constituents) == 1``), scans each element and replaces it with
        ``operation(x)`` in-place. For binary rules, scans consecutive pairs and replaces each
        matching (x, y) with a `SentenceFragment` (or `Sentence` if ``is_clause=True``).
        Unlike `apply()`, which operates on a single element or pair, `assemble()` keeps scanning
        after a successful merge and can produce multiple results in one call.

        Examples:
            F0.assemble([_a, _man, _the, _dog])   # binary: merges every Det+CN pair
            F2.assemble([_knife, _fork, _spoon])  # unary: applies lenition to every CN

        Parameters:
            seq (`SyntacticChain`):         The chain to scan; elements may be `Word`, `Morpheme`, or `PhraseStructure`.
            marker (`str`):                 Optional marker for the resulting phrase structure (binary rules only).
                                            When ``None`` (default), a fresh auto-generated marker is used per merge.
            first_instance_only (`bool`):   If ``True``, stops after the first successful merge. Default is ``False``.

        Returns:
            tuple: The modified chain with matching elements/pairs replaced by the rule result.
        """
        window = len(self.constituents)
        input_list = list(seq)
        i = 0
        while i <= len(input_list) - window:
            result = self.apply(*input_list[i:i + window], marker=marker)
            if not isinstance(result, tuple):
                input_list[i:i + window] = [result]
                if first_instance_only:
                    break
                if window == 1:
                    i += 1
            else:
                i += 1
        result = tuple(input_list)
        if len(result) == 1 and isinstance(result[0], PhraseStructure):
            return result[0]
        return result


class ConstructionRule(SyntheticRule):
    """A rule governing the synthetic construction of a LexicalItem from a fixed sequence of Phonemes.

    Attributes:
        category (`FeatureSet`):        The set of categorical features of the object produced by the rule.
        phonemes (`PhonemicSequence`):  The required phoneme sequence for this construction.
        is_word (`bool`):               If ``True``, the product of ``apply()`` is a ``Word``; otherwise a ``Morpheme``.
        token (`str`):                  Optional ASCII token override. Defaults to the XSAMPA concatenation of ``phonemes``.
    """

    def __init__(self, phonemes: Sequence[Phoneme], category: FeatureSet, is_word: bool = False, token: str = None):
        if token is not None and not token.isascii():
            raise ValueError(f"token must contain only ASCII characters, got {token!r}")
        super().__init__(category)
        self.phonemes = tuple(phonemes)
        self.is_word = is_word
        self.token = token

    @memoized_parameterless_method
    def __repr__(self) -> str:
        ipa = ''.join(p.ipa for p in self.phonemes)
        features = '{' + ','.join(repr(f) for f in self.category) + '}'
        return f'ConstructionRule | /{ipa}/ → {features}'

    def apply(self, *args: Union[Phoneme, Sequence[Phoneme]]) -> Union['Word', 'Morpheme', Tuple[Phoneme, ...]]:
        """Applies the construction rule if the supplied phonemes exactly match the rule's required sequence.

        The supplied phonemes are compared against ``self.phonemes``. If they match exactly, a
        ``Morpheme`` or ``Word`` is returned depending on ``self.is_word``. If they do not match,
        the input is returned unchanged — analogous to the behaviour of ``SyntaxRule.apply()``
        on a feature mismatch.

            F.apply(p1, p2, p3)   →   Morpheme(token)          (match, is_word=False)
            F.apply(p1, p2, p3)   →   Word([morpheme], ...)     (match, is_word=True)
            F.apply(p1, p2, p3)   →   (p1, p2, p3)             (no match)

        Parameters:
            *args:  A single ``Sequence[Phoneme]`` (list, tuple, etc.), or any number of ``Phoneme`` objects.

        Returns:
            A ``Morpheme`` (``is_word=False``) or ``Word`` (``is_word=True``) on a successful match,
            or the input phoneme tuple unchanged on a mismatch.
        """
        phonemes: Tuple[Phoneme, ...] = tuple(args[0]) if len(args) == 1 and isinstance(args[0], ABCSequence) else tuple(args)
        if phonemes != self.phonemes:
            return phonemes
        ipa = ''.join(p.ipa for p in phonemes)
        token = self.token if self.token else ''.join(p.xsampa for p in phonemes)
        morpheme = Morpheme(ipa, self.category, token=token, phonemes=self.phonemes)
        morpheme.sign = self.phonemes
        morpheme.rules = (self,)
        if self.is_word:
            word = Word(ipa, [morpheme], self.category, token=token, phonemes=self.phonemes)
            word.sign = self.phonemes
            word.rules = (self,)
            return word
        return morpheme


class GrammarRule:

    def __init__(self, marker: str, synthetic_rule: SyntheticRule, semantic_rule: 'SemanticRule'):
        self.marker = marker
        self.syntactic_rule = synthetic_rule
        self.semantic_rule = semantic_rule

    def apply(self, syntactic_objects: SyntacticChain, semantic_expressions: list, marker: str = None) -> Tuple[Union[SyntacticObject, Tuple], Union[NLTKExpression, 'Expression']]:
        """Applies both the syntactic and semantic rules to their respective input sequences.

        Parameters:
            syntactic_objects:      Sequence of `SyntacticObject`s forwarded to ``self.syntactic_rule.apply()``.
            semantic_expressions:   Sequence of `Expression` or `NLTKExpression` semantic values forwarded to
                                    ``self.semantic_rule``, which stores the applied combinator `G(x)`.
            marker:                 Optional marker for the resulting phrase structure.

        Returns:
            ``(syntactic_result, semantic_result)`` — the phrase structure and composed expression.
        """
        syntactic_result = self.syntactic_rule.apply(*syntactic_objects, marker=marker)
        if isinstance(syntactic_result, tuple):
            return syntactic_result, None  # skip semantic evaluation; assemble() checks syn_result first
        y = semantic_expressions[0]
        z = semantic_expressions[1] if len(semantic_expressions) > 1 else NLTKExpression.fromstring(r'\A . A')
        semantic_result = eta_reduce(ApplicationExpression(ApplicationExpression(self.semantic_rule.expression, y), z).simplify())
        return syntactic_result, semantic_result
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the semantic rule.

        Returns:
            The standard string representation of the semantic rule.
        """
        return(f'GrammarRule | {self.syntactic_rule.formula.replace("->", "→")} : {self.semantic_rule.expression}')
    
    def assemble(self, syntactic_objects: SyntacticChain, semantic_expressions: list, marker: str = None, first_instance_only: bool = False):
        """Folds the grammar rule across two parallel sequences of syntactic objects and semantic expressions.

        The two sequences must be the same length; a ``ValueError`` is raised otherwise.

        Merging is carried out **bottom-up**: the syntactic objects are the sole arbiter of whether
        a composition step applies at a given position. When ``self.syntactic_rule`` matches a window
        of syntactic objects, the semantic expressions at the *same* window positions are immediately
        composed using ``self.semantic_rule``. Neither sequence is modified unless both operations
        succeed, keeping them in lock-step. This mirrors classical bottom-up compositionality, where
        syntactic structure licenses and determines the form of the corresponding semantic operation.

        Both lists are scanned with a **greedy** sliding window: on a successful merge the index
        does *not* advance, so the newly merged object is immediately re-tested against the next
        element, allowing left-to-right chaining in a single pass. The window advances only on
        syntactic mismatch or ``SemanticMergeError``.

        Parameters:
            syntactic_objects:      Sequence of `SyntacticObject`s.
            semantic_expressions:   Parallel sequence of `Expression` or `NLTKExpression` values.
            marker:                 Optional marker forwarded to the syntactic rule.
            first_instance_only:    If ``True``, stops after the first successful application.

        Returns:
            ``(syntactic_result, semantic_result)`` — unwrapped scalars if both sequences collapsed
            to a single element, otherwise both returned as tuples.
        """
        if len(syntactic_objects) != len(semantic_expressions):
            raise ValueError(
                f"syntactic_objects and semantic_expressions must be the same length "
                f"(got {len(syntactic_objects)} and {len(semantic_expressions)})"
            )
        window = len(self.syntactic_rule.constituents)
        syn_list = list(syntactic_objects)
        sem_list = list(semantic_expressions)
        i = 0
        while i <= len(syn_list) - window:
            try:
                syn_result, sem_result = self.apply(
                    syn_list[i:i + window],
                    sem_list[i:i + window],
                    marker=marker
                )
                if not isinstance(syn_result, tuple):
                    syn_list[i:i + window] = [syn_result]
                    sem_list[i:i + window] = [sem_result]
                    if first_instance_only:
                        break
                    if window == 1:
                        i += 1
                else:
                    i += 1
            except SemanticMergeError:
                i += 1
        if len(syn_list) == 1:
            return syn_list[0], sem_list[0]
        return tuple(syn_list), tuple(sem_list)

    #TODO: merge() is currently broken — self.semantic_rule.apply() requires (x, y, z) positional
    # args but merge() passes the raw SyntacticChain. Fixing this requires either (a) accessing a
    # Language context to look up get_meaning() for each constituent, or (b) rethinking the
    # GrammarRule API so that merge() receives pre-computed semantic values alongside the chain.
    def merge(self, seq: SyntacticChain):
        """Carries out both aspects of the linguistic merge-operation. The merge operation as 
        described by Chomsky is a binary operation that takes two syntactic objects (which can be 
        words or already-built structures) and combines them into a new, hierarchically structured 
        unit. The output is a set containing the two merged elements.

            Input: Two syntactic objects (α and β).
            Output: A new object K = {α, β}.
            Label: One of the elements (α or β) typically projects its label to K, determining 
            the syntactic category of the new unit (e.g., a Verb Phrase (VP) or a Noun Phrase (NP)).

        `idio` conceives of the merge operation as necessarily the associate of a grammar-rule, where
        the product is a phrase structure (containing the two merged elements) posessing a head with 
        a single syntactic feature.

        There are two aspects of the operation, one public (F) and one private (G), each coinciding 
        with one another.

            F : G
        
        Returns:
            A syntactic phrase structure and logical expression.

        References:
            Chomsky (1995) "The Minimalist Program"
            Chomsky (2000) "Minimalist Inquiries: The Framework"
        """
        return self.syntactic_rule.apply(seq), self.semantic_rule.apply(seq)
        
        
        
## TODO: analyze() - takes 
##   i) a MorphemicSequence of `Morpheme` objects --> `Word`, or
##   ii) a list of `Word` objects --> `Sentence`
## TODO  is_valid(SpeechAct) i.e. obeys phonotactics
## TODO: is_word(SpeechAct)

## RuleSet = List[Tuple[GrammarRule, GrammarRule]]
     
class Language:
    """Models the apparatus by which a language is materialized, wherein a set of conventions are adopted concerning the function of a finite set of syntactic rules and semantic rules, together associating the operations involving some particular set of signs with the logical characterization of updates on information-states within a dynamic update-semantic system.

    Attributes:
        struct (`dict`): The philosophically basic constructs that define a language. Contains the following entries:
            sylect:         The set of the syntactic rules and primitives constituting the material character of the language.
            idiolect:       The set of the semantic rules and primitives constituting the mental character of the language.
            grammar:        The pairing of syntactic rules and semantic rules constituting the use of the language.
            
        The following attributes are the technically/analytically superstructural breakdowns that may be used to study and characterize a given language:
            lexicon:        The lexical inventory setting up the words and morphemes used in the language.
                ** Here, we set up the usage of the word "token" as the marker of a lexical item for computational purposes.
            phonemic_inventory:      The system of all sounds used in the language.
            syntax:         The system of syntactic rules of the language.
            
        _fmt_string (`str`): Formatting string used for HTML output.
        
    Methods:
        decode_gloss():         Produce a `MorphemicSequence`, `SyntacticChain`, `Word`, or `Sentence` from a gloss string.
        display():              Show some linguistic analytic data as a table.
        get_leipzig_items():    Returns the lines of the Leipzig gloss of a `Morpheme` with proper hyphenation.
        get_leipzig():          Returns an HTML table for the standard Leipzig gloss of a `Morpheme`.
        is_valid_word():        Checks if a SyntacticChain or SpeechAct constitutes a grammatically-recognized word in the language.
        lex():                  Get a word or morpheme which is understood in the language.
        pronounce():            Produce an `SpeechAct` from a `Morpheme`, `Word`, or `Sentence`.
        read():                 Ingest a sequence of letters of the alphabet understood by the language.
        show_leipzig():         Displays an HTML rendering of the standard Leipzig gloss of the input given.
        sound_out():            Give the phonetic transcription of a letter of the alphabet of a language.
    """
    
    
    
    def __init__(self, struct: dict, name: str='Unnamed'):
        """Initializes a `Language` object from its supporting datasets.

        Parameters:
            struct:     Key-value structure containing all linguistic features of the model. Obtained by calling `idio.load()` 
                        and supplying the appropriate directory path.
            name:       Name of the language, i.e. 'English', 'French', etc.
            
        """
        
        # Struct schemas       
        with open(path.dirname(path.abspath(__file__)) + "/utils/schemata.json", "r") as f:
            schema = json.load(f)
                
        # name of the language
        self.name = name
        
        # Primary structs
        _required = {'mediolect', 'idiolect', 'grammar'}
        if not _required.issubset(struct.keys()):
            raise ValueError(f"struct is missing required components: {_required - struct.keys()}")
        self.struct = struct

        ## Post-process
        for component in ('mediolect', 'idiolect','grammar'):
            self.struct[component] = self.struct[component][list(schema[component].keys())]

        ## Derived mediolect columns — inferred from formula patterns
        _med      = self.struct['mediolect']
        _formulas = _med['SyntaxRuleFormula'].fillna('')

        ## IsLexical
        _grammatical_objects = set(
            self.struct['grammar'].loc[
                self.struct['grammar']['SemanticRuleName'].isin(
                    set(self.struct['idiolect']['Marker'].dropna())
                ),
                'SyntaxRuleName'
            ].dropna()
        )

        _is_construct   = _formulas.str.match(_PHONEMIC_SEQ)
        _is_grammatical = _med['Marker'].isin(_grammatical_objects)
        _med = _med.assign(IsLexical=(_is_construct & _is_grammatical).astype(int))

        ## IsWord
        _participates_in_iso: set = set()
        for _f in _formulas:
            for _l, _r in _ISOLATIVE_ADDITION.findall(_f):
                _participates_in_iso.update((_l, _r))

        def _output_in_isolative(formula: str) -> bool:
            m = _MAPSTO_CATEGORY.search(formula)
            if not m:
                return False
            return bool({c.strip() for c in m.group(1).split(',')} & _participates_in_iso)

        _is_lexical   = _med['IsLexical'] == 1
        _is_isolative = _formulas.apply(_output_in_isolative)

        _med = _med.assign(IsWord=(_is_lexical & _is_isolative).astype(int))
        self.struct['mediolect'] = _med
  
        
        # --- SUPERSTRUCTURAL DATA --- #

        # Phonemic inventory
        self.phonemic_inventory = self.struct['mediolect']\
            .query("IsPrimitive == 1")\
            [list(schema['phonemic_inventory'].keys())]

        # Alphabet
        # self.alphabet = Alphabet(data=features['Alphabet']) if 'Alphabet' in features.keys() else None

        # Lexicon
        self.lexicon = self.struct['grammar'][['Marker','SyntaxRuleName','SemanticRuleName']]\
            .rename(columns={'Marker':'Token'})\
            .merge(self.struct['mediolect'], how='left', left_on='SyntaxRuleName', right_on='Marker')\
            .merge(self.struct['idiolect'][['Marker','SemanticRuleFormula']], how='left', left_on='SemanticRuleName', right_on='Marker')\
            [list(schema['lexicon'].keys())]

        # Morphology
        self.morphology = self.struct['mediolect']\
            .query("IsLexical == 1")\
            [list(schema['morphology'].keys())]

        # Syntax
        self.syntax = self.struct['mediolect']\
            .query("IsPrimitive == 0 & IsLexical == 0 & IsFeature == 0")\
            [list(schema['syntax'].keys())]
        
        # Formatting string for html output
        self._fmt_string = """
        <style>
            table {
                border-collapse: collapse;
            }
            th, td {
                border: none;
                text-align: left !important;
                padding: 4px;                   /* Reduced padding */
                height: 8px !important;         /* Set specific height */
                line-height: 16px !important;    /* Set line height */
                background-color: white;
                color: black;
                font-size: 12px !important;
            }
        </style>"""

        # Precomputed indexes for O(1) marker/token lookups (avoids rebuilding the hash index on every call)
        self._mediolect_idx  = self.struct['mediolect'].set_index('Marker')
        self._grammar_idx    = self.struct['grammar'].set_index('Marker')
        self._idiolect_idx   = self.struct['idiolect'].set_index('Marker')
        self._lexicon_idx    = self.lexicon.set_index('Token')
        self._features_idx   = self.struct['mediolect'].query("IsFeature == 1").set_index('Marker')
        self._primitive_xsampa = [t[1:-1] for t in self.struct['mediolect'].query("IsPrimitive == 1").Marker.values]

        # Per-instance caches for parsed rules (formula strings are only parsed once per unique marker)
        self._syntactic_rule_cache: dict = {}
        self._semantic_rule_cache: dict = {}
        
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current language model.

        Returns:
            The standard string representation of the current language model.
        """
        
        return(f"Language | {self.name}")
        
    
    
    
    # GRAMMATICAL OBJECT DEFINITION
    
    def get_syntactic_feature(self, s: object):
        """Function to look up syntactic features with associated descriptor.
        
        Returns:
            Set of syntactic features.
        """
        ## Simple lookup of feature codes
        if isinstance(s, str):
            try:
                raw = self._idiolect_idx.loc['^' + s, 'SemanticRuleFormula']
                meaning = NLTKExpression.fromstring(raw) if raw and not pd.isna(raw) else None
            except KeyError:
                meaning = None
            if re.fullmatch(r'\{[^}]+\}', s):
                ## Set notation like "{CN, NN}" — parse each member, look each up individually, share the meaning
                markers = [m.strip() for m in s[1:-1].split(',')]
                return {Feature(m, descriptor=self._features_idx.loc[m, 'Description'], meaning=meaning) for m in markers}
            else:
                row = self._features_idx.loc[s]
                return Feature(s, descriptor=row['Description'], meaning=meaning)
        ## Look up multiple feature codes as in a set
        elif isinstance(s, set):
            return set([self.get_syntactic_feature(phi) for phi in s])
        else:
            raise ValueError("Input must be string or set!")
    
    def parse_syntactic_rule(self, marker: str=None, form: str=None, is_clause: bool=False):
        """Parses a syntactic rule formula from a string like:
        
            "A -> B"
        
        Returns:
            Constituent, head, and rule objects.
            
        """
        
        ## if unspecified, assign a random marker name by default
        if not marker:
            marker = 'F_#' + random_string()
        
        
        antecedent, consequent = form.split(' -> ')

        ## Tokenise consequent: handles plain "CN" or set notation "{CN, NN}"
        c_tokens = re.findall(r'\{[^}]+\}|\w+', consequent)
        if len(c_tokens) != 1:
            raise ValueError(f"Consequent must be a single feature or set, got: {consequent!r}")
        c = c_tokens[0]

        ## Construction Rules -> Lexical Items
        if is_phonetic(antecedent):
            constituents = self.read_phonemes(antecedent) ## `Constituents`
            head = self.get_syntactic_feature(c) ## `Head`
            syntactic_operation = 'concat'

        ## Syntactic Rules -> Phrase Structures
        else:
            ## Tokenise antecedent treating {…} groups as atomic: handles plain names and set-notation in any position
            tokens = re.findall(r'\{[^}]+\}|\w+', antecedent)

            ## A -> B  (unary; A may be "{A1, A2}")
            if len(tokens) == 1:
                syntactic_operation = None
                syntactic_feature_a = self.get_syntactic_feature(tokens[0])
                constituents = (syntactic_feature_a,)

            ## A B -> C  or  A + B -> C  (binary; A or B may be "{A1, A2}")
            elif len(tokens) == 2:
                syntactic_operation = 'agg' if re.search(re.escape(_sign['agg']), antecedent) else 'iso'
                syntactic_feature_a = self.get_syntactic_feature(tokens[0])
                syntactic_feature_b = self.get_syntactic_feature(tokens[1])
                constituents = (syntactic_feature_a, syntactic_feature_b)

            else:
                raise ValueError(f"Invalid formula: {form}!")

            head = self.get_syntactic_feature(c)
            
                
        return SyntaxRule(marker=marker, formula=form, constituents=constituents, head=head, operation=syntactic_operation, is_clause=is_clause)

    def parse_semantic_rule(self, marker: str=None, form: str=None):
        """Parses a semantic rule formula from a string like:
        
            "lambda x: Formula('_man', [Term(x)])"
        
        Returns:
            Rule object.
            
        """
        
        ## if unspecified, assign a random marker name by default
        if not marker:
            marker = 'G_#' + random_string()
            
        return SemanticRule(marker, form)
            
            
    # TEXT HANDLING
    
    def read_phonemes(self, text: str, system: str='XSAMPA', debug: bool=False) -> PhonemicSequence:
        """Parses a sequence of `Phoneme` objects from a phonetic text string like:
        
            '[m{n]' -> (<Phoneme> /m/, <Phoneme> /ae/, <Phoneme> /n/)
        
        Returns:
            A PhonemicSequence, or sequence of `Phoneme` objects.
            
        """
        
        if is_phonetic(text):
            
            text = text[1:-1]
            possible_phoneme_strings = self._primitive_xsampa
            n_graphs = [t for t in possible_phoneme_strings if len(t) > 1]
            
            symbols = handle_n_graphs(text, n_graphs)

            if debug: print(symbols)
            result = [Phoneme(s) for s in symbols]
            
            return tuple(result)
            
            
        else:
            raise ValueError("Input must be a string of phonetic text enclosed in brackets [].")
     
    def read_letters(self, token: str) -> OrthographicSequence:
        """Reads a token string in as a sequence of letters.
        
        Returns:
            OrthographicSequence of `Letter` objects.
            
        """
        return tuple([Letter(char) for char in token])
    
       
    # LINGUISTIC STRUCTS
    
    def display_table(self, item: str):
        """Shows the "struct" dataset of patterns/rules adopted in a language
        
        Returns:
            Dataframe containing the various elements.
            
        """
        if item in self.struct.keys():
            display(self.struct[item])
        else:
            raise ValueError(item + " is not a recognized basic linguistic struct!")
      
    
    # LINGUISTIC OBJECT ACCESSORS
    
    def get_rule(self, id: str) -> GrammarRule:
        """Grabs a rule from the 'grammar' struct based on its lookup name, i.e. L0, L1, etc.

        Returns:
            `GrammarRule` object.

        Ex: eng.get_rule('L0')
            >>> GrammarRule | Det CN → NP : \\A B.A(B)

        """
        syntactic_rule_name = self._grammar_idx.loc[id, 'SyntaxRuleName']
        semantic_rule_name  = self._grammar_idx.loc[id, 'SemanticRuleName']

        syntactic_rule = self.get_syntactic_rule(syntactic_rule_name)

        m = re.fullmatch(r'(\w+)\((\^.+)\)', semantic_rule_name.strip())
        if m:
            G = eval(m.group(1))
            head_function_key = m.group(2)
            try:
                raw = self._idiolect_idx.loc[head_function_key, 'SemanticRuleFormula']
                head_function = NLTKExpression.fromstring(raw) if raw and not pd.isna(raw) else None
            except KeyError:
                head_function = None
            if head_function is None:
                raise ValueError(
                    f"No SemanticRuleFormula found for head function key '{head_function_key}' — "
                    f"add an entry to the idiolect CSV"
                )
            if isinstance(head_function, NLTKExpression):
                semantic_rule = SemanticRule(id, ApplicationExpression(G.expression, head_function).simplify())
            elif callable(head_function):
                if G.marker == 'G0':
                    G = lambda a: lambda b: a(b)
                elif G.marker == 'G1':
                    G = lambda a: lambda b: lambda c: a(c)(b)
                else:
                    raise SemanticMergeError(f"Combinator marker {G.marker} not recognized.")
                semantic_rule = SemanticRule(id, G(head_function))
            else:
                raise SemanticMergeError(f"Arguments must be callable or NLTKExpression, got {type(head_function).__name__}")

        else:
            try:
                ## look up the semantic rule designator in the idiolect
                formula = self._idiolect_idx.loc[semantic_rule_name, 'SemanticRuleFormula']
            except KeyError:
                raise ValueError(
                    f"No SemanticRuleFormula found for key '{semantic_rule_name}' — "
                    f"add an entry to the idiolect CSV"
                )
            semantic_rule = SemanticRule(id, formula)

        return GrammarRule(id, syntactic_rule, semantic_rule)
    
    def get_syntactic_rule(self, id: str) -> SyntaxRule:
        """Grabs a rule from the 'mediolect' struct based on its unique lookup name, i.e. F0, F1, etc.
        
        Returns:
            `SyntaxRule` object.
            
        Ex: eng.syntactic_rule('F0')
            >>> <SyntaxRule> Det CN -> NP
        
        """
        if id not in self._syntactic_rule_cache:
            row = self._mediolect_idx.loc[id]
            formula = row['SyntaxRuleFormula']
            is_clause = bool(row['IsClause'])
            self._syntactic_rule_cache[id] = self.parse_syntactic_rule(id, formula, is_clause=is_clause)
        return self._syntactic_rule_cache[id]
        
    def get_semantic_rule(self, id: str) -> SemanticRule:
        """Grabs a rule from the 'idiolect' struct based on its unique lookup name, i.e. G0, G1, etc.
        
        Returns:
            `SemanticRule` object.
            
        Ex: eng.semantic_rule('F0')
            >>> <SemanticRule> Det CN -> NP
        
        """
        if id not in self._semantic_rule_cache:
            formula = self._idiolect_idx.loc[id, 'SemanticRuleFormula']
            self._semantic_rule_cache[id] = self.parse_semantic_rule(id, formula)
        return self._semantic_rule_cache[id]
        
    def get_lexical_item(self, token: str=None, gloss: str=None, phonemic: str=None) -> 'LexicalItem':
        """Returns a `Word` or `Morpheme` for a given entry in the lexicon.

        Constructor parameters are derived from the `SyntaxRuleFormula` column: the antecedent
        (`/xsampa/`) is parsed into a `PhonemicSequence`, the consequent (`-> Feature`) into a
        `FeatureSet`. `IsWord` governs whether a `Word` (wrapping a single `Morpheme`) or a bare
        `Morpheme` is returned.

        Parameters:
            token:    Text token to look up (e.g. `'man'`).
            gloss:    Morphological gloss lookup — not yet implemented.
            phonemic: X-SAMPA phonemic lookup — not yet implemented.

        Returns:
            `Word` if `IsWord == 1`, `Morpheme` otherwise.
        """

        if token is not None:
            if token not in self.lexicon['Token'].values:
                raise KeyError(f"No lexical entry for token: `{token}`.")
            row = self._lexicon_idx.loc[token]
        elif gloss is not None:
            raise NotImplementedError("gloss lookup not yet implemented.")
        elif phonemic is not None:
            raise NotImplementedError("phonemic lookup not yet implemented.")
        else:
            raise ValueError("Must specify one of: token, gloss, or phonemic.")

        formula = row['SyntaxRuleFormula']
        if not _PHONEMIC_SEQ.match(formula):
            raise ValueError(
                f"`{token}` has a non-phonemic formula `{formula}` — not a directly constructable lexical item."
            )

        rule    = self.parse_syntactic_rule(row['SyntaxRuleName'], formula)
        phonemes = rule.constituents
        features = rule.head if isinstance(rule.head, set) else {rule.head}
        marker   = row['SyntaxRuleName']

        if int(row['IsWord']) == 1:
            morpheme = Morpheme(marker, features, phonemes=phonemes)
            return Word(marker, morpheme, features, token=token)
        else:
            return Morpheme(marker, features, token=token, phonemes=phonemes)
    
    
    def get_phonemes(self, token: str) -> PhonemicSequence:
        """Returns the `PhonemicSequence` associated with a given token in this language.

        Parameters:
            token: The string token identifying a lexical item (e.g. ``'man'``).

        Returns:
            The sequence of `Phoneme` objects corresponding to the lexical item's pronunciation.
        """
        row = self._grammar_idx.loc[token]
        return self.get_syntactic_rule(row['SyntaxRuleName']).constituents

    def get_features(self, token: str) -> FeatureSet:
        """Returns the `FeatureSet` associated with a given token in this language.

        Parameters:
            token: The string token identifying a lexical item (e.g. ``'man'``).

        Returns:
            The set of syntactic features for the lexical item.
        """
        row = self._grammar_idx.loc[token]
        head = self.get_syntactic_rule(row['SyntaxRuleName']).head
        return head if isinstance(head, set) else {head}

    def get_meaning(self, token: str):
        """Returns the semantic `Expression` associated with a given `LexicalItem` in this language.

        Parameters:
            lexical_item: A `LexicalItem` or `Morpheme` object.

        Returns:
            The logical expression representing the lexical item's meaning.
        """
        row = self._grammar_idx.loc[token]
        return self.get_semantic_rule(row['SemanticRuleName']).expression

    def get_gloss(self, token: str) -> tuple:
        """Returns the gloss strings associated with a given token in this language.

        Parameters:
            token: The string token identifying a lexical item (e.g. ``'man'``).

        Returns:
            A tuple of (gloss_text, gloss_morphemic).
        """
        L = self._grammar_idx.query("IsPrimitive == 1").loc[token]
        syntax_rule_name = L.SyntaxRuleName
        gloss_text = self._mediolect_idx.loc[syntax_rule_name, 'GlossText']
        gloss = self._mediolect_idx.loc[syntax_rule_name, 'GlossMorphemic']
        gloss_morphemic = gloss_text if pd.isna(gloss) else gloss
        return (gloss_text, gloss_morphemic)

    #TODO: sound_out() references self.phonemes which is not a Language attribute — needs rewrite
    # to use self._mediolect_idx or self.phonemic_inventory to look up phoneme by XSAMPA key.
    def sound_out(self, _input: Letter) -> SpeechAct:
        """The standard phonetic pronunciation of a letter as it is understood in a given Language.
        
        Returns:
            The standard pronunciation of the letter as an utterance containing a sequence of exactly 1 `Phoneme` object.
            
        """
        
        if isinstance(_input, Letter):
            xsampa = _input.xsampa
            
            if not pd.isna(_input.xsampa):
                pronunciation = self.phonemes[xsampa]
            else: # (hard sign)
                pronunciation = None
            
            output : SpeechAct = [pronunciation]
            
            return(output)
            
        else:
            raise TypeError("Unsupported type")

    #TODO: parse_syntax() is a stub — references self.struct['syntax'] (not a valid key; use
    # self.syntax instead) and the body is incomplete (the str branch is unimplemented).
    def parse_syntax(self, _input: object) -> PhraseStructure:
        """Generates a `PhraseStructure` object given either a sequence of individual `SyntacticObject` objects or a stribng of text containing the tokens corresponding to them.
        """
        syntax = self.struct['syntax'].query('IsPrimitive == 0').set_index('Tag')
        
        if isinstance(_input, str):
            pass
        elif isinstance(_input, tuple):
            if {type(s) for s in _input} == {Word}:
                
                chain = _input
                print(chain)
                
            else:
                raise ValueError("Sequence contains objects of invalid type!")
        else:
            raise ValueError("Invalid input type!")

    #TODO: decode_gloss(), get_leipzig_items(), get_leipzig(), show_leipzig() all reference
    # removed API (OntologicalPrimitive, DialecticPrimitive, .lexicon._data, _input.gloss,
    # morphology.get(), morphology.analyze()). These methods need a full rewrite against the
    # current Language/LexicalItem API before they can be used or documented.

    def decode_gloss(self, _input: str, level='sentences'):
        """Reads in a gloss string and creates a sequence of the linguistic objects at the specified compositional level, but does NOT generate an understanding their meaning or the relationships between them in a sentence.
        
        Parameters:
            _input: String to be read
            level: {'morphemes', 'syntactic_objects','words','syntax_elements','phrase_structures','sentences'}, default = 'sentences', Level of analysis at which the examination is desired
        
        Examples:
            ('1sg.ABS-MOTION-0', 'morphemes') 
                -> [<OntologicalPrimitive> `1sg.ABS-`,  <DialecticPrimitive> `-MOTION-`,  <FunctionalTag> `-0`]
            ('3sg.ABS-MOTION-0 human-MASCULINE-0', 'words') 
                -> [<Word> `3sg.ABS-MOTION-0`, <Word> `human-MASCULINE-0`]
            ('3sg.ABS-MOTION-0 human-MASCULINE-0', 'morphemes') 
                -> [[<OntologicalPrimitive> `3sg.ABS-`, <DialecticPrimitive> `-MOTION-`, <FunctionalTag> `-0`], 
                    [<OntologicalPrimitive> `human-`,  <DialecticPrimitive> `-MASCULINE-`,  <FunctionalTag> `-0`]]
        
        Returns:
            A SyntacticChain of `SyntacticObject` objects.
            
        """
        
        tokens = _input.split(' ') # separate tokens by spaces
        token_gloss_sequences = [w.split('-') for w in tokens]
        
        _LEXICAL_ITEM_MORPHOCONSTRUCTS_ = [l.morphemes for l in self.lexicon._data.LexicalItemObject.values]
        _LEXICAL_ITEM_MORPHOCONSTRUCTS_DICT_ = {row.Gloss: row.LexicalItemObject.morphemes for key, row in self.lexicon._data.iterrows()}
        
        
        
        i = 0
        morphemes = []
        for gloss_sequence in token_gloss_sequences:
        
            # within each token, create `Morpheme` objects from strings
            token_morphemes = [self.morphology.get(g) for g in gloss_sequence]
            morphemes.append(token_morphemes)
            
            # check for unrecognized gloss strings
            if None in token_morphemes:
                raise ValueError(f"Input contains unrecognized gloss strings: {', '.join(['`'+g+'`' for g in gloss_sequence if self.morphology.morphemes.get(g) == None])}")
                
            else:
                tokens[i] = token_morphemes
                
            # recognize lexical items, leave leftover morphemes
            
            found_lexical_items = contains_subsequence(main_list=_LEXICAL_ITEM_MORPHOCONSTRUCTS_, search_list=token_morphemes)
            
            ## ----- DEBUGGING
            ## print(f">> Found LexicalItems: {found_lexical_items}")
            
            for morpho_construct in found_lexical_items:
                
                ## ----- DEBUGGING
                ## print(f"...Checking: {morpho_construct}")
                
                
                search_lexicon_result = self.lexicon._data[self.lexicon._data.Gloss == '-'.join([m.gloss for m in morpho_construct])]
                replacement_lexical_item = search_lexicon_result.iloc[0]['LexicalItemObject']
                
                ## ----- DEBUGGING
                ## display(search_lexicon_result)
                ## print(replacement_lexical_item)
            
                modified_search_list = replace_subsequences(search_list=token_morphemes, subsequences=[morpho_construct], replacement=replacement_lexical_item)
                token_morphemes = modified_search_list
            
            tokens[i] = token_morphemes
            i = i + 1

            ## ----- DEBUGGING
            ## print(f">> Modified search list: {modified_search_list}")
            
            
        if level == 'morphemes':
            if len(morphemes) == 1: # (if single word)
                morphemes = morphemes[0]
            return(morphemes)
        
        elif level == 'syntactic_objects':
            if len(tokens) == 1: # (if single word)
                tokens = tokens[0]
            return(tokens)
        
        else:
            pass

        
            
        # create words from syntactic objects
        words = [Word(token, [], set()) for token in tokens if self.is_valid_word(token)]
        
        if level == 'words':
            return(words)
        else:
            pass
            
        
        #TODO:   
        # create syntax elements
        # create sentence
            
           
        
        return(tokens)  
    
    def get_leipzig_items(self, _input: Morpheme) -> tuple:
        """Gets the lines of the standard Leipzig gloss of a morpheme with appropriate morpheme-boundary hyphens.
        
        Parameters:
            _input: `Morpheme` object to analyze
            
        Returns:
            Returns the strings for the Object-Language, Phonetic, and Gloss lines of the Leipzig gloss
        """
        
        # Line content
        # TODO: replace with SpellingAlphabet.spell() from orthography extension
        obj_lang_line = (_input.token or _input.marker) if _input != self.morphology.get('0') else _NULL_
        phonetic_line = ''.join([p.ipa for p in self.pronounce(_input)]) if _input != self.morphology.get('0') else _NULL_
        gloss_line = _input.gloss
        
        # Add morpheme-boundary hyphens to object-language and gloss lines
        if isinstance(_input, OntologicalPrimitive):
            obj_lang_line = obj_lang_line + "-"
            phonetic_line = phonetic_line + "-"
            gloss_line = apply_smallcaps(gloss_line) + "-"
        
        elif isinstance(_input, DialecticPrimitive):
            obj_lang_line = "-" + obj_lang_line + "-"
            phonetic_line = "-" + phonetic_line + "-"
            gloss_line = "-" + gloss_line + "-"
            
        else:
            obj_lang_line = "-" + obj_lang_line
            phonetic_line = "-" + phonetic_line
            gloss_line = "-" + apply_smallcaps(gloss_line)
        
        return(obj_lang_line, phonetic_line, gloss_line)
    
    
    def get_leipzig(self, _input: Morpheme) -> str:
        """Gets a rendering of the standard Leipzig gloss of a morpheme as an HTML table.
        
        Parameters:
            _input: `Morpheme` object to analyze
            
        Returns:
            Returns the HTML code for the Leipzig gloss
        """
        
        if isinstance(_input, Morpheme):
            
            # Get line content
            obj_lang_line, phonetic_line, gloss_line = self.get_leipzig_items(_input)
             
            # Display Leipzig gloss with description
            return(f"""<!DOCTYPE html>
            <html>
                <head>{self._fmt_string}</head>
                <body>
                    <table>
                        <tr>
                            <td><b>{obj_lang_line}</b></td>
                        </tr>
                        <tr>
                            <td>/{phonetic_line}/</td>
                        </tr>
                        <tr>
                            <td><code>{gloss_line}</code></td>
                        </tr></table> <!-- Keep these tags on the same line to signify end of table. -->
                </body>
            </html>
            """) 
            
            
        else:
            raise TypeError("Unsupported type. `get_leipzig()` requires an input of type `Morpheme`.")
            
    
    def show_leipzig(self, _input):
        """Displays an HTML rendering of the standard Leipzig gloss of the input given.
        
        Parameters:
            _input: `Morpheme`, `Word`, or `Sentence` object to diagram
        """
        
        # `Morpheme` objects
        if isinstance(_input, Morpheme):
            
            # Line content
            html_content = self.get_leipzig(_input)
            
            ## ----- DEBUGGING
            ## display(HTML(html_content))
            
            # Add description line to the Leipzig gloss
            description_text = _input.description
            content_with_description = html_content.replace(
                '</tr></table>',
                f'</tr><tr><td><i>{description_text}</i></td></tr></table>'
            )
            display(HTML(content_with_description)) 
            
        # `Word` objects
        elif isinstance(_input, Word):
            
            _LEIPZIG_ = {
                'obj_lang':    '*__OBJ_LANG_LINE__*',
                'phonetic':    '*__PHONETIC_LINE__*',
                'gloss':       '*__GLOSS_LINE__*',
            }
            
            base_html_content = f"""<!DOCTYPE html>
            <html>
                <head>{self._fmt_string}</head>
                <body>
                    <table>
                        <tr>{_LEIPZIG_['obj_lang']}</tr>
                        <tr>{_LEIPZIG_['phonetic']}</tr>
                        <tr>{_LEIPZIG_['gloss']}</tr>
                    </table>
                </body>
            </html>
            """

            # Break up the `Word` into its constituent `Morpheme` objects
            line_content = []
            i = 0
            for m in self.morphology.analyze(_input):
                
                # Increment morpheme position counter
                i = i + 1
                
                # Get line content
                obj_lang_line, phonetic_line, gloss_line = self.get_leipzig_items(m)
                
                # **Exception to 'x-' format for personal pronouns, converts to '-x-' format.
                if m.is_personal_pronoun() and i > 1: 
                    obj_lang_line = "-" + obj_lang_line
                    phonetic_line = "-" + phonetic_line
                    gloss_line = "-" + gloss_line
                
                line_content.append(
                    {
                        'obj_lang': f'<td><b>{obj_lang_line}</b></td>',
                        'phonetic': f'<td>{phonetic_line}</td>',
                        'gloss':    f'<td><code>{gloss_line}</code></td>' 
                    }
                )
                
            # Populate base html block table with cell content for the individual Leipzig gloss lines
            html_content = base_html_content
            for line, template in _LEIPZIG_.items():
                html_content = html_content.replace(template, ''.join([c[line] for c in line_content]))
            
            ## ----- DEBUGGING
            ## print(html_content)
            
            display(HTML(html_content)) 
            
        
        #TODO: `Sentence`
            
        else:
            raise TypeError("Unsupported type.")




# # # UPDATE SEMANTICS # # #

class Proposition:
    """A propositional content unit wrapping a logical expression.

    **May 2026: Updated to be compatible with logical constructs from the NLTK semantic logic module.
    See https://www.nltk.org/howto/logic.html for documentation.

    Attributes:
        expression: A logical expression — a `utils.logic.Expression`,
                    an `nltk.sem.logic.Expression`, or a callable (e.g. a lambda).
                    
    """

    def __init__(self, expression: Union[Expression, NLTKExpression, Callable]):
        if not (isinstance(expression, (Expression, NLTKExpression)) or callable(expression)):
            raise TypeError(
                f"expression must be a utils.logic.Expression, "
                f"nltk.sem.logic.Expression, or callable, got {type(expression).__name__}"
            )
        self.expression = expression

    def __repr__(self) -> str:
        return f"⊢ {self.expression}"


class InformationStateIndexer:
    """A spatiotemporal-epistemic index over `Model` objects for an `InformationState`.

    Behaves like a dict keyed by any hashable value, mapping to `Model` objects.
    The key at `InformationState.default_index` always holds the immediate model.
    """

    def __init__(self, data: dict = None):
        self._data = data if data is not None else {}

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value: Model):
        self._data[key] = value

    def __contains__(self, key) -> bool:
        return key in self._data

    def keys(self):
        return self._data.keys()

    def pop(self, key):
        return self._data.pop(key)


class InformationState:
    """An information-state (σ) defined by some subjective domain of logical entities and propositional content intuited at time t.
    
    Attributes:
        _id:            Unique identifier for the information-state.
        model:          The semantic model supplying contextual logical content to the information-state.
        time:           The moment in time at which the information-state is intuited.
        domain:         The so-called "subjective domain" of all logical entities accessible to the information-state.
        topic:          The domain of focus containing only those topic-relevant logical entities.
        propositions:   All atomic expressions asserted as true in the information-state.
        index:          `InformationStateIndexer` — a spatiotemporal-epistemic index mapping hashable keys to `Model` objects.
                        The key ``default_index`` always holds the immediate (local, present) model — i.e. ``self.model``.
                        Non-default keys may hold speculative or non-strictly existent models (past, future, counterfactual,
                        hypothetical, etc.) that are not subject to the same conditions of strict present existence as the
                        immediate index.
        default_index:  The key under which the immediate state is stored in ``index``. Defaults to ``0``. Use
                        ``set_default_index()`` to rename it to any hashable value (e.g. ``'t0'``, ``'now'``).
        
    Methods:
        attend():               Place an entity or set of entities into the topic of focus.
        set_default_index():    Update ``default_index`` to a key already present in ``index``.
        evaluate():             Get the correspondence truth-valuation of an expression in an information-state.
        interpret():            Get the object-domain referrent of an entity in the domain of an information-state.
        irrelevant():
        relevant():
        
        
    """
    def __init__(self, model: Model, topic: set={}):
        """Initializes an `InformationState` object from its relevant semantic model.

        Parameters:
            model:     A semantic model defined by some objective domain (or objects) of objects and interpretation-function specified by a collection of atomic property-entity inherences.
            
        """       
        
        self._id = random_string()                
        self.model = model
        
        #TODO: Confirm we do not need this
        # self.domain = set(self.model.constant_interpretations.keys())
        
        # domain of focus
        self.topic = {Term(x) for x in topic}
        
        # get UTC time, formatted as 'HH:MM:SS'
        utc_time = time.gmtime()
        self.time = time.strftime("%H:%M:%S", utc_time)

        self.index = InformationStateIndexer({0: self.model})
        self.default_index = 0
        
        
    
    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current language model. Outputs the domain and propositional content, cutting off the sequence of elements past third item. Also outputs the time and unique identifier.

        Returns:
            The standard string representation of the current language model.
        """
        return(f"InformationState | t = {self.time}  (#{self._id})")
    
    
    def attend(self, topic: object):
        """Places an entity or set of entities into the topic of focus.
        """
        if isinstance(topic, str):
            topic = {topic}
        elif isinstance(topic, set):
            pass
        else:
            raise TypeError("Parameter `topic` must be a string or set of strings!")
        
        # verify that the topic specifies a set of terms already present in the domain of the information-state
        assert len(topic & self.model.constant_interpretations.keys()) > 0

        attended = InformationState(self.model, topic=({str(x) for x in self.topic} | topic))
        attended.index = InformationStateIndexer({**self.index, self.default_index: attended.model})
        attended.default_index = self.default_index
        return attended

    def set_default_index(self, key) -> None:
        """Renames the default index key in ``index`` and updates ``default_index``.

        The immediate state (currently at ``index[default_index]``) is re-keyed to ``key``
        and ``default_index`` is updated accordingly. All other entries in ``index`` are
        left unchanged.

        Parameters:
            key:    Any hashable value to use as the new key for the immediate state.
                    For example, ``'t0'``, ``0``, or ``'now'``.
        """
        self.index[key] = self.index.pop(self.default_index)
        self.default_index = key

    #TODO: Add user_guide example for propositions(focus=...) — demonstrates retrieving only the
    # propositional content relevant to a specific subset of entities in the domain.
    def propositions(self, focus: set=None, fmt: str='model_params', index=None) -> set:
        """Returns the propositional content of the present information-state.

        Parameters:
            focus:      A topic-domain used to generate only a focused subset of the total propositional content,
                        if applicable.
            fmt:    Desired output type
                Options:
                    'model_params'      tuple of objects specifying property-inherents and functional input-outputs, for use as
                                        parameters of `logic.Model()` constructor.
                    'set'               python set of logical expressions
            index:  Key into ``self.index`` specifying which model to draw propositional content from. Defaults to
                    ``self.default_index`` (the immediate model) if not provided.

        """
        model = self._resolve_model(index)
        if focus:
            top = self.topic

            topic_constant_interpretations = {term: obj for term, obj in model.constant_interpretations.items() if term in {str(x) for x in top}}
            topic_obj_domain = set(model.objects) & {model.constant_interpretations[str(x)] for x in top}
            obj_symbols = {obj: term for term, obj in model.constant_interpretations.items() if obj in topic_obj_domain}

            topic_property_interpretations = {R: set([tuple(inherents) for inherents in inherent_subset if len(topic_obj_domain & set(inherents)) > 0]) for R, inherent_subset in model.property_interpretations.items()}

            if fmt == 'model_params':
                return topic_property_interpretations
            elif fmt == 'set':
                props = set([Formula(R, [Term(obj_symbols[x]) for x in inherents]) for R, inherent_subset in topic_property_interpretations.items() for inherents in inherent_subset])
                funcs = set([Formula('=', [Term(f, [Term(obj_symbols[x]) for x in _input]), Term(obj_symbols[_output])]) for f, graph in model.function_interpretations.items() for _input, _output in graph.items() if topic_obj_domain & (set(_input) | {_output})])
                return props | funcs

        else:
            if fmt == 'set':
                obj_symbols = {obj: term for term, obj in model.constant_interpretations.items()}
                props = set([Formula(R, [Term(obj_symbols[x]) for x in inherents]) for R, inherent_subset in model.property_interpretations.items() for inherents in inherent_subset])
                funcs = set([Formula('=', [Term(f, [Term(obj_symbols[x]) for x in _input]), Term(obj_symbols[_output])]) for f, graph in model.function_interpretations.items() for _input, _output in graph.items()])
                return props | funcs
            return model.property_interpretations
               
    def _resolve_model(self, index) -> Model:
        """Returns the model associated with the given index key, or the immediate model if index is None."""
        if index is None:
            return self.model
        if index not in self.index:
            raise KeyError(f"Index key {index!r} is not present in this state's index.")
        return self.index[index]

    #TODO: Add user_guide example for evaluate(topic_relevance=True) — demonstrates how
    # evaluation scopes to the topic domain set by attend(), returning None for formulas that
    # do not involve any entity currently in focus.
    def evaluate(self, formula: Formula, topic_relevance: bool=False, index=None) -> bool:
        """Returns the rational truth-valuation of a logical `Formula` with respect to the present information-state.

        Parameters:
            topic_relevance:    If `True`, interprets the expression if and only if it is relevant to an entity in the
                                topic-domain, else returns None. If `False`, interprets the expression in the scope of the entire domain.
            index:              Key into ``self.index`` specifying which model to evaluate against. Defaults to
                                ``self.default_index`` (the immediate model) if not provided.
        """
        model = self._resolve_model(index)

        if topic_relevance:
            # check that the formula is relevant to the topic domain
            top = self.topic
            topic_constant_interpretations = {term: obj for term, obj in model.constant_interpretations.items() if term in {str(x) for x in top}}
            topic_obj_domain = set(model.objects) & {model.constant_interpretations[str(x)] for x in top}

            # get propositional content in focus
            # TODO: incorporate `function_interpretations` here as well
            P = {R: set([tuple(inherents) for inherents in inherent_subset if len(topic_obj_domain & set(inherents)) > 0]) for R, inherent_subset in model.property_interpretations.items()}

            # generate a new topic-model based only upon the topic-domain and propositional content in focus
            topic_model = Model(topic_obj_domain, topic_constant_interpretations, P, {})

            ### DEBUG ###
            ## print(topic_model)

            try:
                return(topic_model.evaluate_formula(formula))

            except AssertionError: ## i.e., if formula constants are not in the topic-model constant interpretations
                if not formula.constants().issubset(topic_model.constant_interpretations.keys()):
                    return None
                else:
                    raise RuntimeError("some other error occurred.")

        else:
            return model.evaluate_formula(formula)

    def interpret(self, term: Term, index=None):
        """Returns the object-domain referrent of a logical `Term` with respect to the present information-state.

        Parameters:
            index:  Key into ``self.index`` specifying which model to interpret against. Defaults to
                    ``self.default_index`` (the immediate model) if not provided.
        """
        return self._resolve_model(index).evaluate_term(term)

    def update(self, delta: 'Update') -> 'InformationState':
        """Applies an `Update` to this information-state, returning a new `InformationState`.

        Parameters:
            delta:  The `Update` to apply. ``delta.index`` determines which model in ``self.index``
                    is targeted; ``None`` targets the immediate (default) model.

        Returns:
            A new `InformationState` with the update incorporated. ``self`` is returned unchanged
            if ``delta.content`` is ``None``.
        """
        if delta.content is None:
            return self

        expr = delta.content.expression
        target_key = delta.index if delta.index is not None else self.default_index
        model = self._resolve_model(delta.index)

        #TODO: Here, I want to add the proposition being added to self.propositions if there is no abstraction in the expression. Else, the abstract must be applied to an object in the self.domain. Either that, or an object must be created. This should be an object in the topic if one is defined, else, I am not yet sure how to determine which object should be the argument. Ordinarily, the human faculty of reason makes a judgement automatically to do this.
        #TODO: Explore the utility of the inspect module for accomplishing this. Ex: import inspect; f = lambda x: Expression.parse(f'_walks({x})');inspect.signature(f) -> (x) — parameter names and defaults | inspect.getsource(f) -> source string, if available (not in REPL)
        if callable(expr):
            # TODO: apply lambda to topic terms and add resulting ground formulas to model
            pass

        elif isinstance(expr, NLTKExpression):
            # TODO: handle nltk.sem.logic.LambdaExpression case
            pass

        elif isinstance(expr, Term) and is_constant(expr.root):
            # bare constant term — attend to it
            return self.attend(expr.root)

        elif isinstance(expr, Formula) and is_property(expr.root) and not expr.free_variables():
            # ground atomic formula — look up object-domain values and extend property interpretations
            objects = tuple(model.constant_interpretations[str(arg)] for arg in expr.arguments)
            new_props = {R: set(tuples) for R, tuples in model.property_interpretations.items()}
            new_props[expr.root] = new_props.get(expr.root, set()) | {objects}

            new_model = Model(
                objects=model.objects,
                constant_interpretations=model.constant_interpretations,
                property_interpretations=new_props,
                function_interpretations=model.function_interpretations
            )

            new_sigma = InformationState(
                new_model if target_key == self.default_index else self.model,
                topic={str(x) for x in self.topic}
            )
            new_sigma.index = InformationStateIndexer({**self.index, target_key: new_model})
            new_sigma.default_index = self.default_index
            return new_sigma

        else:
            raise TypeError(f"Unsupported Proposition content for update: {type(expr).__name__}")


class Update:
    """An update (δ) on an information-state bearing some meaningful content, for example, a sentence in a language affording a propositional import of information in context.

    Attributes:
        content:    The meaningful content of the update — a `Proposition`, or `None`.
        index:      The spatiotemporal-epistemic index at which the update is asserted. A hashable key
                    into `InformationState.index`, or `None` for the immediate (default) index.
        time:       The UTC time at which the update was constructed.
    """

    def __init__(self, content: Union[None, Proposition, Callable] = None, index=None):
        self._id = random_string()
        utc_time = time.gmtime()
        self.time = time.strftime("%H:%M:%S", utc_time)
        self.content = content
        self.index = index

    @memoized_parameterless_method
    def __repr__(self) -> str:
        return f"Update | t = {self.time}  (#{self._id})"


class Program:
    """A dynamic-semantic update progam (Π); a rule-governed sequence of successive information-state updates. 

        Π = {Σ, Δ}

    Attributes:
        InformationSpace:   The ordered sequence of information-states traversed by the program.
        FunctionSpace:      The ordered sequence of propositions driving each update step.
    """

    def __init__(self, InformationSpace: List[InformationState], FunctionSpace: List[Update]):
        self.InformationSpace = InformationSpace
        self.FunctionSpace = FunctionSpace


# ** Linguistic Utilities ** #

def is_utterance(_input: list) -> bool:
    """Checks whether input is an SpeechAct, i.e. an ordered sequence of `Phoneme` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an SpeechAct, `False` otherwise
    """
    return(set([isinstance(s, Phoneme) for s in _input]) == {True})
     
def is_syntactic_chain(_input: list) -> bool:
    """Checks whether input is a SyntacticChain, i.e. an ordered sequence of `SyntacticObject` objects.
    
    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is an SpeechAct, `False` otherwise
    """
    return(set([isinstance(s, SyntacticObject) for s in _input]) == {True})
        
def is_lexical_item_sequence(_input: list) -> bool:
    """Checks whether input is an ordered sequence of lexical items, i.e. whole words and/or morphemes.

    Parameters:
        _input: Sequence to check

    Returns:
        `True` if input is a valid lexical item sequence, `False` otherwise
    """
    return(set([isinstance(s, LexicalItem) for s in _input]) == {True})  
    
def is_phonetic(_input: str) -> bool:
    """Checks whether input is a string of phonetic text.
    
    Parameters:
        _input: Text to check

    Returns:
        `True` if input is a valid string ofphonetic text, `False` otherwise
    """
    # Matches bracket IPA [m{n] or forward-slash XSAMPA /m{n/
    if re.search(r'^\[.*\]$', _input) or re.search(r'^/[^/]+/$', _input):
        return True
    else:
        return False

def parse_semantic_formula(symbolic: str, varindex: int = 0) -> object:
    """Reads in a semantic expression string as a python object.
    
    Returns:
        A predicate-logical `Term` if the expression string encodes a logical constant
        A python lambda-function if the expression string encodes a lambda-abstract
    """
    if not symbolic:
        return 'lambda x: x', I
    
    if re.search('__var__', symbolic):
        symbolic = symbolic.replace('__var__', VAR_SEQ[varindex])
        
    logical = eval(symbolic)
        
    return symbolic, logical
    
def load(path: str, name: str='English (Demo)') -> Language:
    """Loads a `Language` corresponding to a semantic model defined by a JSON file.
    
    Expected configuration files:

        idiolect.csv        The set of private objects associated with language-use.
        mediolect.csv       The set of public objects common to a language-community.
        grammar.csv         The system of association of idiolectic and mediolectic rules constituting a language.

    Produces the following tables:
        phonemic_inventory.csv       The system of phonemes in the language.
        grammar.csv         The system of syntactic-semantic update-rule correspondences in the language.
        syntax.csv          Phrase/feature patterns for clauses and phrases.
        lexicon.csv         Lexical entries (lemmas/morphemes) with POS/gloss/pronunciation.
        alphabet.csv        Orthography/phoneme mapping with Unicode forms.
        
    * = Required
        
    """
    
    # preprocess - drop '/' from end
    path = path[:-1] if path[-1] == '/' else path
    
    # get struct directory contents
    dir = listdir(f'{path}/struct/')
    
    # check all necessary components present
    assert 'mediolect.csv' in dir
    assert 'idiolect.csv' in dir
    assert 'grammar.csv' in dir
    
    # load datasets
    mediolect = pd.read_csv(f'{path}/struct/mediolect.csv')
    idiolect = pd.read_csv(f'{path}/struct/idiolect.csv')
    grammar = pd.read_csv(f'{path}/struct/grammar.csv')

   
    # instantiate and return `Language` object
    return Language({
        'mediolect':    mediolect,
        'idiolect':     idiolect,
        'grammar':      grammar
    }, name=name)  

def load_information_state(name: str) -> InformationState:
    """Loads an `InformationState` corresponding to a semantic model defined by a JSON file.

    Pass a bare model name (e.g. ``'socrates'``) to load from the bundled
    ``data/demo/models/`` directory, or a full file path ending in ``.json``.

    Expected Format:

        | Key                           | Value                                                                                         |
        --------------------------------|-----------------------------------------------------------------------------------------------|
        | objects                       | Array of object-name strings                                                                  |
        | constant_interpretations      | Object mapping constant symbols to object-names                                               |
        | property_interpretations      | Object mapping relation names to arrays of argument arrays                                    |
        | function_interpretations      | Object mapping function names to arrays of {"input": [...], "output": "..."} entries          |

    `function_interpretations` is optional. Each entry must cover the full Cartesian product of the objects
    for its arity (i.e. the function must be total).

    """

    # resolve bare name to bundled models directory
    if not name.endswith('.json'):
        _dir = path.dirname(path.abspath(__file__)).replace('\\', '/')
        resolved = f'{_dir}/../data/demo/models/{name}.json'
    else:
        resolved = name[:-1] if name[-1] == '/' else name

    # load datasets
    with open(resolved, "r") as f:
        data = json.load(f)

    # check all necessary components present
    assert 'objects' in data
    assert 'constant_interpretations' in data
    assert 'property_interpretations' in data

    # get and preprocess `Model` parameters
    objects = set(data['objects'])
    constant_interpretations = data['constant_interpretations']
    property_interpretations = {R: set([tuple(inherents) for inherents in inherent_subset]) for R, inherent_subset in data['property_interpretations'].items()}
    # optional symbolic functional assignments are possible if needed
    function_interpretations = {f: {tuple(entry['input']): entry['output'] for entry in entries} for f, entries in data.get('function_interpretations', {}).items()}

    # instantiate `Model` object
    model = Model(objects=objects, constant_interpretations=constant_interpretations, property_interpretations=property_interpretations, function_interpretations=function_interpretations)

    # instantiate and return `InformationState` object
    return InformationState(model=model)
 
def load_builtin(item: str) -> object:
    """Loads a built-in object from the `idio` package.
    """
    dir = path.dirname(path.abspath(__file__)).replace('\\','/')
    
    
    objects = {
        "demo": {
            "type": "Language",
            "args": {"name": "English (Demo)"}
        },
        "chomsky": {
            "type": "Language",
            "args": {"name": "Chomsky, N. (1957). Syntactic Structures. The Hague: Mouton & Co."}
        },
        "socrates": {
            "type": "InformationState",
            "args": {}
        },
        "alphabet": {
            "type": "Alphabet",
            "args": {}
        }
    }

    # try:
    _type = objects[item]['type']
    kwargs = objects[item]['args']

    if _type == 'Language':
        return load(f"{dir}/../data/{item}", **kwargs)
    elif _type == 'InformationState':
        return load_information_state(f"{dir}/../data/demo/models/{item}.json")
    elif _type == 'Alphabet':
        csv_path = f"{dir}/../data/demo/ortho/alphabet.csv"
        data = pd.read_csv(csv_path, dtype=str).fillna('')
        return Alphabet(data)
    else:
        return None
            
    # except:
        # raise ValueError(f"Item {item} not recognized.")
