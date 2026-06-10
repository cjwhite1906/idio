# Adapted from the materials accompanying the book:
# 'Mathematical Logic through Python' by Gonczarowski and Nisan, Cambridge University Press. 
# www.LogicThruPython.org
# (c) Yannai A. Gonczarowski and Noam Nisan, 2017-2022

# Class structures adapted from a solution set by Harris J. Bolus. Accessed July 23, 2024.
# https://github.com/hjbolus/Mathematical-Logic-Through-Python


from __future__ import annotations
from functools import lru_cache
from typing import AbstractSet, Mapping, Optional, Sequence, Set, Tuple, Union, Generic, TypeVar
from utils.tools import frozen, frozendict, memoized_parameterless_method

import re

class __prefix_with_index_sequence_generator:
    """ A generator for a sequence of the form 'z1', 'z2', 'z3', ..., where the
    prefix 'z' is customizable. """

    def __init__(self, prefix: str) -> None:
        self.__prefix = prefix
        self.__counter = 0

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        self.__counter = self.__counter + 1
        return self.__prefix + str(self.__counter)

    def _reset_for_test(self) -> None:
        """ Reset this generator. For use by tests only """
        self.__counter = 0

#: A generator for fresh variable names. The first call to
#: `next`\ ``(``\ `fresh_variable_name_generator`\ ``)`` will return ``'z1'``,
#: the second call to `next`\ ``(``\ `fresh_variable_name_generator`\ ``)`` will
#: return ``'z2'``, and so on.
fresh_variable_name_generator: Iterator[str] = \
    __prefix_with_index_sequence_generator('z')

#: A generator for fresh constant names. The first call to
#: `next`\ ``(``\ `fresh_constant_name_generator`\ ``)`` will return ``'e1'``,
#: the second call to `next`\ ``(``\ `fresh_constant_name_generator`\ ``)`` will
#: return ``'e2'``, and so on.
fresh_constant_name_generator: Iterator[str] = \
    __prefix_with_index_sequence_generator('e')

# Unicode values for Greek symbols
_GREEKS_ = {
    'epsilon':  chr(int('03B5', 16)),
    'lambda':   chr(int('03BB', 16)),
    'phi':      chr(int('03C6', 16)),
    'psi':      chr(int('03C8', 16)),
    'xi':       chr(int('03BE', 16)),
    'zeta':     chr(int('03B6', 16)),
    'eta':      chr(int('03B7', 16))
}

VAR_SEQ = ('x','y','z','u','v','w')


##TODO: Other combinaors as needed
# ===== COMBINATORIAL LOGIC
I = lambda x : x

    
def convert_greeks(s: str) -> str:
    """Converts greek letter names to greek letter symbols
    
    Parameters:
        s: String to be converted.

    Returns:
        A new string with greek symbols.
    """
    for name, letter in _GREEKS_.items():
        s = s.replace(name, letter) # replace lowercase instances
        s = s.replace(name.title(), letter) # replace Title-case instances
    return(s)
 
    
    
# ===== PROPOSITIONAL LOGIC

"""
Understands the following constraints on the initial letters used to define Terms:
    T, F:   constants
    p-z:    variables

"""

@lru_cache(maxsize=100) # Cache the return value of split_str
def split_str(string, debug=False): #returns any operator, constant, (, ), or variable if it's the first character.
    if string and string[0] == '-':
        if debug: print("> (a)")
        prefix, suffix = string[:2], string[2:]
        
    elif string and string[0] == '<':
        if debug: print("> (b)")
        prefix, suffix = string[:3], string[3:]
        
    elif string.lower() in _GREEKS_.keys():
        prefix, suffix = string, ''
    
    else:
        if debug: print("> (c)")
        prefix, suffix = string[:1], string[1:]

    if prefix and (is_variable(prefix) or is_function(prefix)): ## CW added is_function to this line
        if debug: print("> (d)")
        while suffix and suffix[0].isnumeric():
            prefix += suffix[0]
            suffix = suffix.replace(suffix[0], '', 1)
            
    if debug: print(f"> prefix, suffix = {prefix}, {suffix}")
    return prefix, suffix
   
@lru_cache(maxsize=100) # Cache the return value of is_propositional_variable
def is_propositional_variable(string: str) -> bool:
    """Checks if the given string is a variable name. (Propositional Logic)

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a variable name, ``False`` otherwise.
    """
    # CW added _GREEKS_ functionality
    if type(string) == str:
        return ((string[0] >= 'P' and string[0] <= 'S') and (len(string) == 1 or string[1:].isdecimal())) \
        or string.lower() in _GREEKS_.keys()
    else:
        return False

@lru_cache(maxsize=100) # Cache the return value of is_propositional_constant
def is_propositional_constant(string: str) -> bool:
    """Checks if the given string is a constant. (Propositional Logic)

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a constant, ``False`` otherwise.
    """
    return string == 'T' or string == 'F'

class Expression:
    """Abstract base for all symbolic expression types in the logic module.

    Subclasses: `PropositionalFormula`, `Term`, `Formula`.
    """

    @staticmethod
    def parse(string: str) -> 'Expression':
        """Parses the given string into a `Term` or `Formula`.

        Dispatches to `Term.parse` if the string begins with a constant,
        variable, or function name and contains no ``=`` (i.e. is not an
        equality formula). Dispatches to `Formula.parse` in all other cases.

        Parameters:
            string: string to parse.

        Returns:
            A `Term` or `Formula` whose string representation is the given string.
        """
        sample = string[0]
        if is_constant(sample) or is_variable(sample) or is_function(sample):
            if '=' not in string:
                return Term.parse(string)
        return Formula.parse(string)


@frozen
class PropositionalFormula(Expression):
    """An immutable propositional formula in tree representation, composed from
    variable names, and operators applied to them.

    Attributes:
        root (`str`): the constant, variable name, or operator at the root of
            the formula tree.
        first (`~typing.Optional`\\[`Formula`]): the first operand of the root,
            if the root is a unary or binary operator.
        second (`~typing.Optional`\\[`Formula`]): the second operand of the
            root, if the root is a binary operator.
    """
    root: str
    first: Optional[PropositionalFormula]
    second: Optional[PropositionalFormula]

    def __init__(self, root: str, first: Optional[PropositionalFormula] = None, second: Optional[PropositionalFormula] = None):
        """Initializes a `PropositionalFormula` from its root and root operands.

        Parameters:
            root: the root for the formula tree.
            first: the first operand for the root, if the root is a unary or
                binary operator.
            second: the second operand for the root, if the root is a binary
                operator.
        """
        if is_propositional_variable(root) or is_propositional_constant(root):
            assert first is None and second is None
            self.root = root
        elif is_unary(root):
            assert first is not None and second is None
#             self.root, self.first = root, first
            self.root = root
            self.first = first if isinstance(first, PropositionalFormula) else PropositionalFormula(first)
        else:
            assert is_binary(root)
            assert first is not None and second is not None
#             self.root, self.first, self.second = root, first, second
            self.root = root
            self.first = first if isinstance(first, PropositionalFormula) else PropositionalFormula(first)
            self.second = second if isinstance(second, PropositionalFormula) else PropositionalFormula(second)

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current formula.

        Returns:
            The standard string representation of the current formula.
        """
        if is_propositional_constant(self.root) or is_propositional_variable(self.root):
            string = self.root

        elif is_unary(self.root):
            string = self.root + self.first.__repr__()

        else:
            assert is_binary(self.root)
            string = '(' + self.first.__repr__() + self.root + self.second.__repr__() + ')'
        return string
        # Harris J. Bolus - Task 1.1

    def __eq__(self, other: object) -> bool:
        """Compares the current formula with the given one.

        Parameters:
            other: object to compare to.

        Returns:
            ``True`` if the given object is a `PropositionalFormula` object that equals the
            current formula, ``False`` otherwise.
        """
        return isinstance(other, PropositionalFormula) and str(self) == str(other)

    def __ne__(self, other: object) -> bool:
        """Compares the current formula with the given one.

        Parameters:
            other: object to compare to.

        Returns:
            ``True`` if the given object is not a `PropositionalFormula` object or does not
            equal the current formula, ``False`` otherwise.
        """
        return not self == other

    def __hash__(self) -> int:
        return hash(str(self))

    @memoized_parameterless_method
    def variables(self) -> Set[str]:
        """Finds all variable names in the current formula.

        Returns:
            A set of all variable names used in the current formula.
        """
        if is_propositional_variable(self.root):
            return {self.root}

        elif is_unary(self.root):
            if is_propositional_variable(self.first):
                first = {self.first}
            else:
                first = self.first.variables()

            return first

        elif is_binary(self.root):
            if is_propositional_variable(self.first):
                first = {self.first}
            elif not is_propositional_constant(self.first):
                first = self.first.variables()

            if is_propositional_variable(self.second):
                second = {self.second}
            elif not is_propositional_constant(self.second):
                second = self.second.variables()

            return first | second

        else:
            return set()
        # Harris J. Bolus - Task 1.2

    @memoized_parameterless_method
    def operators(self) -> Set[str]:
        """Finds all operators in the current formula.

        Returns:
            A set of all operators (including ``'T'`` and ``'F'``) used in the
            current formula.
        """
        operators = set()
        if not is_propositional_variable(self.root):
            operators = operators | {self.root}

        if is_unary(self.root):
            return operators | self.first.operators()

        elif is_binary(self.root):
            return operators | self.first.operators() | self.second.operators()

        return operators

        # Harris J. Bolus - Task 1.3

    @staticmethod
    def _parse_prefix(string: str, debug: bool = False) -> Tuple[Union[PropositionalFormula, None], str]:
        """Parses a prefix of the given string into a formula.

        Parameters:
            string: string to parse.

        Returns:
            A pair of the parsed formula and the unparsed suffix of the string.
            If the given string has as a prefix a variable name (e.g.,
            ``'x12'``) or a unary operator followed by a variable name, then the
            parsed prefix will include that entire variable name (and not just a
            part of it, such as ``'x1'``). If no prefix of the given string is a
            valid standard string representation of a formula then returned pair
            should be of ``None`` and an error message, where the error message
            is a string with some human-readable content.
        """
        prefix, suffix = split_str(string)
        if debug: print(f"> prefix, suffix = '{prefix}', '{suffix}'")
        
        if prefix and (is_propositional_constant(prefix) or is_propositional_variable(prefix)):
            if debug: print(">> (is_propositional_constant(prefix) or is_propositional_variable(prefix))")
            return PropositionalFormula(prefix), suffix

        elif is_unary(prefix):
            root = prefix
            first, suffix = PropositionalFormula._parse_prefix(suffix)
            if first is None:
                return first, suffix
            else:
                return PropositionalFormula(root, first), suffix

        elif prefix == '(':
            if debug: print(">> prefix == '('")
            first, suffix = PropositionalFormula._parse_prefix(suffix)
            if debug: print(f">>> first, suffix == '{first}', '{suffix}'")
            
            if first is None:
                return first, suffix

            root, suffix = split_str(suffix)
            if not is_binary(root):
                return None, 'Unexpected symbol {} in {}'

            second, tail = PropositionalFormula._parse_prefix(suffix)
            if second is None:
                return second, tail

            if not tail.startswith(')'):
                return None, 'Unexpected symbol {} in {}'.format(tail[:1], tail)

            return PropositionalFormula(root, first, second), tail[1:]

        else:
            return None, "Unexpected input {}".format(string)
        # Harris J. Bolus - Task 1.4


    @staticmethod
    def is_formula(string: str, debug: bool = False) -> bool:
        """Checks if the given string is a valid representation of a formula.

        Parameters:
            string: string to check.

        Returns:
            ``True`` if the given string is a valid standard string
            representation of a formula, ``False`` otherwise.
        """
        prefix, suffix = PropositionalFormula._parse_prefix(string)
        if debug: print(f"prefix, suffix = {prefix}, {suffix}")
        
        while suffix:
            try:
                prefix, suffix = PropositionalFormula._parse_prefix(suffix)
            except:
                return False
            if suffix.split(' ')[0] == 'Unexpected':
                return False
        return True
        # Harris J. Bolus - Task 1.5

    @staticmethod
    def parse(string: str) -> PropositionalFormula:
        """Parses the given valid string representation into a formula.

        Parameters:
            string: string to parse.

        Returns:
            A formula whose standard string representation is the given string.
        """
        assert PropositionalFormula.is_formula(string)
        return PropositionalFormula._parse_prefix(string)[0]
        # Harris J. Bolus - Task 1.6

    def polish(self) -> str:
        """Computes the polish notation representation of the current formula.

        Returns:
            The polish notation representation of the current formula.
        """

        if is_unary(self.root):
            first = self.first
            if isinstance(self.first, PropositionalFormula):
                first = PropositionalFormula.polish(first)

            return self.root + str(first)

        elif is_binary(self.root):
            first = self.first
            if isinstance(self.first, PropositionalFormula):
                first = PropositionalFormula.polish(first)

            second = self.second
            if isinstance(self.second, PropositionalFormula):
                second = PropositionalFormula.polish(second)

            return self.root + str(first) + str(second)

        else:
            return self.root
        # Harris J. Bolus - Optional Task 1.7

    @staticmethod
    def _parse_polish_prefix(string: str) -> Tuple[Union[PropositionalFormula, None], str]:
        """Parses a prefix of the given string in polish notation into a formula.

        Parameters:
            string: string to parse.

        Returns:
            A pair containing a formula whose polish notation representation is 
            the given string and the unparsed suffix of the string.
        """
        prefix, suffix = split_str(string)

        if is_propositional_variable(prefix) or is_propositional_constant(prefix):
            return PropositionalFormula(prefix), suffix
    
        elif suffix:
            first, suffix = PropositionalFormula._parse_polish_prefix(suffix)
            
            if is_unary(prefix):
                return PropositionalFormula(prefix, first), suffix
                
            elif is_binary(prefix):
                second, suffix = PropositionalFormula._parse_polish_prefix(suffix)
                return PropositionalFormula(prefix, first, second), suffix
        else:
            return prefix, suffix
        # Harris J. Bolus - Optional Task 1.8

    @staticmethod
    def parse_polish(string: str) -> PropositionalFormula:
        """Parses the given polish notation representation into a formula.

        Parameters:
            string: string to parse.

        Returns:
            A formula whose polish notation representation is the given string.
        """
        return PropositionalFormula._parse_polish_prefix(string)[0]

    def substitute_variables(self, substitution_map: Mapping[str, PropositionalFormula]) -> PropositionalFormula:
        """Substitutes in the current formula, each variable name `v` that is a
        key in `substitution_map` with the formula `substitution_map[v]`.

        Parameters:
            substitution_map: mapping defining the substitutions to be
                performed.

        Returns:
            The formula resulting from performing all substitutions. Only
            variable name occurrences originating in the current formula are
            substituted (i.e., variable name occurrences originating in one of
            the specified substitutions are not subjected to additional
            substitutions).

        Examples:
            >>> PropositionalFormula.parse('((p->p)|r)').substitute_variables(
            ...     {'p': PropositionalFormula.parse('(q&r)'), 'r': PropositionalFormula.parse('p')})
            (((q&r)->(q&r))|p)
        """
        for variable in substitution_map:
            assert is_propositional_variable(variable)
            if self == PropositionalFormula(variable):
                return substitution_map[variable]
            elif is_unary(self.root):
                return PropositionalFormula(self.root, PropositionalFormula.substitute_variables(self.first, substitution_map))
            elif is_binary(self.root):
                return PropositionalFormula(self.root, PropositionalFormula.substitute_variables(self.first, substitution_map), PropositionalFormula.substitute_variables(self.second, substitution_map))
        return self
        # Harris J. Bolus - Task 3.3

    def substitute_operators(self, substitution_map: Mapping[str, PropositionalFormula]) -> PropositionalFormula:
        """Substitutes in the current formula, each constant or operator `op`
        that is a key in `substitution_map` with the formula
        `substitution_map[op]` applied to its (zero or one or two) operands,
        where the first operand is used for every occurrence of ``'p'`` in the
        formula and the second for every occurrence of ``'q'``.

        Parameters:
            substitution_map: mapping defining the substitutions to be
                performed.

        Returns:
            The formula resulting from performing all substitutions. Only
            operator occurrences originating in the current formula are
            substituted (i.e., operator occurrences originating in one of the
            specified substitutions are not subjected to additional
            substitutions).

        Examples:
            >>> PropositionalFormula.parse('((x&y)&~z)').substitute_operators(
            ...     {'&': PropositionalFormula.parse('~(~p|~q)')})
            ~(~~(~x|~y)|~~z)
        """
        for operator in substitution_map:
            assert is_propositional_constant(operator) or is_unary(operator) or is_binary(operator)
            assert substitution_map[operator].variables().issubset({'p', 'q'})

        substitution_map = {operator:substitution_map[operator] for operator in substitution_map if operator in PropositionalFormula.operators(self)}
        if substitution_map:
            if is_propositional_constant(str(self)):
                return substitution_map[str(self)]

            else:
                if is_unary(self.root):
                    if self.root in substitution_map:
                        schema = substitution_map[self.root]
                        first = PropositionalFormula.substitute_operators(self.first, substitution_map)
                        self = PropositionalFormula.substitute_variables(schema, {'p':first})
                    else:
                        self = PropositionalFormula(self.root, PropositionalFormula.substitute_operators(self.first, substitution_map))

                elif is_binary(self.root):
                    if self.root in substitution_map:
                        schema = substitution_map[self.root]
                        first = PropositionalFormula.substitute_operators(self.first, substitution_map)
                        second = PropositionalFormula.substitute_operators(self.second, substitution_map)
                        self = PropositionalFormula.substitute_variables(schema, {'p':first, 'q':second})
                    else:
                        self = PropositionalFormula(self.root, PropositionalFormula.substitute_operators(self.first, substitution_map), PropositionalFormula.substitute_operators(self.second, substitution_map))

        return self
        # Harris J. Bolus - Task 3.4








# ===== PREDICATE LOGIC  

"""
Understands the following constraints on the initial letters used to define Terms:
    
    0-9, a-e, t:                            constants
    u-z:                                    variables
    f-s:                                    functions
    _, F-T:                                 properties

"""  

class ForbiddenVariableError(Exception):
    """Raised by `Term.substitute` and `Formula.substitute` when a substituted
    term contains a variable name that is forbidden in that context.

    Attributes:
        variable_name (`str`): the variable name that was forbidden in the
            context in which a term containing it was to be substituted.
    """
    variable_name: str

    def __init__(self, variable_name: str):
        """Initializes a `ForbiddenVariableError` from the offending variable
        name.

        Parameters:
            variable_name: variable name that is forbidden in the context in
                which a term containing it is to be substituted.
        """
        assert is_variable(variable_name)
        self.variable_name = variable_name

@lru_cache(maxsize=100) # Cache the return value of is_constant
def is_constant(string: str) -> bool:
    """Checks if the given string is a constant name.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a constant name, ``False`` otherwise.
    """
    return (((string[0] >= '0' and string[0] <= '9') or \
             (string[0] >= 'a' and string[0] <= 'e') or \
             (string[0] == 't'))) and \
             string.isalnum()

@lru_cache(maxsize=100) # Cache the return value of is_variable
def is_variable(string: str) -> bool:
    """Checks if the given string is a variable name.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a variable name, ``False`` otherwise.
    """
    return string[0] >= 'u' and string[0] <= 'z' and string.isalnum()

def is_term(string: str) -> bool:
    return is_constant(string) or is_variable(string)

@lru_cache(maxsize=100) # Cache the return value of is_function
def is_function(string: str) -> bool:
    """Checks if the given string is a function name.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a function name, ``False`` otherwise.
    """
    return string[0] >= 'f' and string[0] <= 's' and string.isalnum()

@lru_cache(maxsize=100) # Cache the return value of is_property
def is_property(string: str) -> bool:
    """Checks if the given string is a property name.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a property name, ``False`` otherwise.
    """
    return ((string[0] >= 'F' and string[0] <= 'T') and string.isalnum()) \
        or string[0] == '_'

def separate_property_name(string: str) -> Tuple:
    assert string and is_property(string[0]), print(f'{string} does not start with a property name')
    counter = 0
    while string[counter].isalnum():
        counter += 1
    return string[:counter], string[counter:]

def separate_bracketed_formula(string: str) -> Tuple:
    if (open_bracket := string[0]) not in {'[','('}:
        print(f"{string} doesn't start with a bracket")
        return string
    if open_bracket == '[':
        close_bracket =']'
    else:
        close_bracket = ')'
    counter = 0
    for i,j in enumerate(string):
        if j == open_bracket:
            counter +=1
        elif j == close_bracket:
            counter -=1
        if counter == 0:
            return string[:i+1], string[i+1:]

def separate_operator(string: str) -> list:
    if string[0] in {'&', '|', '+'}:
        return string[0], string[1:]
    elif string[0] == '-':
        assert string[1] in {'>','&','|'}
        return string[0:2], string[2:]
    else:
        assert string[0:3] == '<->'
        return string[0:3], string[3:]

def separate_term(string: str) -> Tuple:
    assert string
    sample = string[0]
    if sample == '_':
        return ('_', string[1:])
    counter = 0
    while counter < len(string) and string[counter].isalnum():
        counter += 1
    if is_constant(sample) or is_variable(sample):
        return string[:counter], string[counter:]

    elif is_function(sample):
        arguments, suffix = separate_bracketed_formula(string[counter:])
        return string[:counter]+arguments, suffix

def separate_function_or_relation_name(string: str) -> Tuple:
    assert string
    counter = 0
    
    # CW: Added logic to allow for underscores
    while string[counter].isalnum() or string[counter] == '_':
        counter += 1
    return string[:counter], *separate_bracketed_formula(string[counter:])

@frozen
class Term(Expression):
    """An immutable predicate-logic term in tree representation, composed from
    variable names and constant names, and function names applied to them.

    Attributes:
        root (`str`): the constant name, variable name, or function name at the
            root of the term tree.
        arguments (`~typing.Optional`\\[`~typing.Tuple`\\[`Term`, ...]]): the
            arguments of the root, if the root is a function name.
    """
    root: str
    arguments: Optional[Tuple[Term, ...]]

    def __init__(self, root: str, arguments: Optional[Sequence[Term]] = None):
        """Initializes a `Term` from its root and root arguments.

        Parameters:
            root: the root for the formula tree.
            arguments: the arguments for the root, if the root is a function
                name.
        """
        if is_constant(root) or is_variable(root):
            assert arguments is None
            self.root = root
        else:
            assert is_function(root)
            assert arguments is not None and len(arguments) > 0
            self.root = root
            self.arguments = tuple(arguments)

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current term.

        Returns:
            The standard string representation of the current term.
        """
        root = self.root
        if is_variable(root) or is_constant(root):
            return root
        else:
            assert type(self) == Term or type(self) == Formula
            return f'{root}({",".join([argument.__repr__() for argument in self.arguments])})'
        # Harris J. Bolus - Task 7.1

    def __eq__(self, other: object) -> bool:
        """Compares the current term with the given one.

        Parameters:
            other: object to compare to.

        Returns:
            ``True`` if the given object is a `Term` object that equals the
            current term, ``False`` otherwise.
        """
        return isinstance(other, Term) and str(self) == str(other)

    def __ne__(self, other: object) -> bool:
        """Compares the current term with the given one.

        Parameters:
            other: object to compare to.

        Returns:
            ``True`` if the given object is not a `Term` object or does not
            equal the current term, ``False`` otherwise.
        """
        return not self == other

    def __hash__(self) -> int:
        return hash(str(self))

    @staticmethod
    def _parse_prefix(string: str) -> Tuple[Term, str]:
        """Parses a prefix of the given string into a term.

        Parameters:
            string: string to parse, which has a prefix that is a valid
                representation of a term.

        Returns:
            A pair of the parsed term and the unparsed suffix of the string. If
            the given string has as a prefix a constant name (e.g., ``'c12'``)
            or a variable name (e.g., ``'x12'``), then the parsed prefix will be
            that entire name (and not just a part of it, such as ``'x1'``).
        """
        if string:
            sample = string[0]
            if is_constant(sample) or is_variable(sample):
                prefix, suffix = separate_term(string)
                return Term(prefix), suffix
            else:
                assert is_function(sample)
                function_name, args, suffix = separate_function_or_relation_name(string)
                arg_suffix = args[1:-1]
                arg_list = []

                while arg_suffix:
                    arg_prefix, arg_suffix = separate_term(arg_suffix)
                    arg_list.append(arg_prefix)
                    if arg_suffix and arg_suffix[0] == ',':
                        arg_suffix = arg_suffix[1:]
                return Term(function_name, [Term._parse_prefix(arg)[0] for arg in arg_list]), suffix
        # Harris J. Bolus - Task 7.3a

    @staticmethod
    def parse(string: str) -> Term:
        """Parses the given valid string representation into a term.

        Parameters:
            string: string to parse.

        Returns:
            A term whose standard string representation is the given string.
        """
        term = Term._parse_prefix(string)[0]
        assert string == str(term), print(f'Ensure that the string {string} is a well-formed term')
        return term
        # Harris J. Bolus - Task 7.3b

    def constants(self) -> Set[str]:
        """Finds all constant names in the current term.

        Returns:
            A set of all constant names used in the current term.
        """
        root = self.root
        if is_constant(root):
            return {root}

        elif is_variable(root):
            return set()

        elif is_function(root):
            constants = set()
            for argument in self.arguments:
                constants = constants | Term.constants(argument)
            return constants
        # Harris J. Bolus - Task 7.5a

    def variables(self) -> Set[str]:
        """Finds all variable names in the current term.

        Returns:
            A set of all variable names used in the current term.
        """
        root = self.root
        if is_variable(root):
            return {root}

        elif is_constant(root):
            return set()

        elif is_function(root):
            variables = set()
            for argument in self.arguments:
                variables = variables | Term.variables(argument)
            return variables
        # Harris J. Bolus - Task 7.5b

    def functions(self) -> Set[Tuple[str, int]]:
        """Finds all function names in the current term, along with their
        arities.

        Returns:
            A set of pairs of function name and arity (number of arguments) for
            all function names used in the current term.
        """
        root = self.root
        functions = set()
        if is_function(root):
            functions = functions | {(root, len(self.arguments))}
            for argument in self.arguments:
                functions = functions | Term.functions(argument)
        return functions
        # Harris J. Bolus - Task 7.5c

    def __len__(self) -> int:
        return len(self.variables()) + len(self.constants()) + len(self.functions())
        # personal task

    def substitute(self, substitution_map: Mapping[str, Term],
                   forbidden_variables: AbstractSet[str] = frozenset()) -> Term:
        """Substitutes in the current term, each constant name `construct` or
        variable name `construct` that is a key in `substitution_map` with the
        term `substitution_map[`construct`]`.

        Parameters:
            substitution_map: mapping defining the substitutions to be
                performed.
            forbidden_variables: variable names not allowed in substitution
                terms.

        Returns:
            The term resulting from performing all substitutions. Only
            constant name and variable name occurrences originating in the
            current term are substituted (i.e., those originating in one of the
            specified substitutions are not subjected to additional
            substitutions).

        Raises:
            ForbiddenVariableError: If a term that is used in the requested
                substitution contains a variable name from
                `forbidden_variables`.

        Examples:
            >>> Term.parse('f(x,c)').substitute(
            ...     {'c': Term.parse('plus(d,x)'), 'x': Term.parse('c')}, {'y'})
            f(c,plus(d,x))

            >>> Term.parse('f(x,c)').substitute(
            ...     {'c': Term.parse('plus(d,y)')}, {'y'})
            Traceback (most recent call last):
              ...
            predicates.syntax.ForbiddenVariableError: y
        """
        for construct in substitution_map:
            assert is_constant(construct) or is_variable(construct)
        for variable in forbidden_variables:
            assert is_variable(variable)

        if not substitution_map:
            return self

        if sinners:= set.union(*[value.variables() for value in substitution_map.values()]) & forbidden_variables:
            raise ForbiddenVariableError(sinners.pop())

        string = str(self)
        if string in substitution_map:
            term = substitution_map[str(self)]
        elif is_variable(string) or is_constant(string):
            term = self
        else:
            term = Term(self.root, [argument.substitute(substitution_map, forbidden_variables) for argument in self.arguments])
        return term
        # Harris J. Bolus - Task 9.1

@lru_cache(maxsize=100) # Cache the return value of is_equality
def is_equality(string: str) -> bool:
    """Checks if the given string is the equality relation.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is the equality relation, ``False``
        otherwise.
    """
    return string == '='

@lru_cache(maxsize=100) # Cache the return value of is_unary
def is_unary(string: str) -> bool:
    """Checks if the given string is a unary operator.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a unary operator, ``False`` otherwise.
    """
    return string == '~'

@lru_cache(maxsize=100) # Cache the return value of is_binary
def is_binary(string: str) -> bool:
    """Checks if the given string is a binary operator.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a binary operator, ``False`` otherwise.
    """
    return string in {'&', '|', '->', '<->', '+', '-|', '-&'}

@lru_cache(maxsize=100) # Cache the return value of is_quantifier
def is_quantifier(string: str) -> bool:
    """Checks if the given string is a quantifier.

    Parameters:
        string: string to check.

    Returns:
        ``True`` if the given string is a quantifier, ``False`` otherwise.
    """
    return string == 'A' or string == 'E'

@frozen
class Formula(Expression):
    """An immutable predicate-logic formula in tree representation, composed
    from relation names applied to predicate-logic terms, and operators and
    quantifications applied to them.

    Attributes:
        root (`str`): the relation name, equality relation, operator, or
            quantifier at the root of the formula tree.
        arguments (`~typing.Optional`\\[`~typing.Tuple`\\[`Term`, ...]]): the
            arguments of the root, if the root is a relation name or the
            equality relation.
        first (`~typing.Optional`\\[`Formula`]): the first operand of the root,
            if the root is a unary or binary operator.
        second (`~typing.Optional`\\[`Formula`]): the second operand of the
            root, if the root is a binary operator.
        variable (`~typing.Optional`\\[`str`]): the variable name quantified by
            the root, if the root is a quantification.
        statement (`~typing.Optional`\\[`Formula`]): the statement quantified by
            the root, if the root is a quantification.
    """
    root: str
    arguments: Optional[Tuple[Term, ...]]
    first: Optional[Formula]
    second: Optional[Formula]
    variable: Optional[str]
    statement: Optional[Formula]

    def __init__(self, root: str,
                 arguments_or_first_or_variable: Union[Sequence[Term],
                                                       Formula, str],
                 second_or_statement: Optional[Formula] = None):
        """Initializes a `Formula` from its root and root arguments, root
        operands, or root quantified variable name and statement.

        Parameters:
            root: the root for the formula tree.
            arguments_or_first_or_variable: the arguments for the root, if the
                root is a relation name or the equality relation; the first
                operand for the root, if the root is a unary or binary operator;
                the variable name to be quantified by the root, if the root is a
                quantification.
            second_or_statement: the second operand for the root, if the root is
                a binary operator; the statement to be quantified by the root,
                if the root is a quantification.
        """
        if is_equality(root) or is_property(root):
            # Populate self.root and self.arguments
            assert isinstance(arguments_or_first_or_variable, Sequence) and not isinstance(arguments_or_first_or_variable, str)
            if is_equality(root):
                assert len(arguments_or_first_or_variable) == 2
            assert second_or_statement is None
            self.root, self.arguments = root, tuple(argument if isinstance(argument, Term) else Term(argument) for argument in arguments_or_first_or_variable)

        elif is_unary(root):
            # Populate self.first
            assert isinstance(arguments_or_first_or_variable, Formula), print(f'{arguments_or_first_or_variable} is {type(arguments_or_first_or_variable)}, should be Formula')
            assert second_or_statement is None
            self.root, self.first = root, arguments_or_first_or_variable

        elif is_binary(root):
            # Populate self.first and self.second
            assert isinstance(arguments_or_first_or_variable, Formula), print(f'{arguments_or_first_or_variable} is {type(arguments_or_first_or_variable)}')
            assert second_or_statement is not None
            self.root, self.first, self.second = \
                root, arguments_or_first_or_variable, second_or_statement

        else:
            assert is_quantifier(root)
            # Populate self.variable and self.statement
            assert isinstance(arguments_or_first_or_variable, str) and \
                   is_variable(arguments_or_first_or_variable)
            assert second_or_statement is not None
            self.root, self.variable, self.statement = root, arguments_or_first_or_variable, second_or_statement

    @memoized_parameterless_method
    def __repr__(self) -> str:
        """Computes the string representation of the current formula.

        Returns:
            The standard string representation of the current formula.
        """
        root = self.root
        if is_equality(root):
            return f'{self.arguments[0].__repr__()}{root}{self.arguments[1].__repr__()}'

        elif is_property(root):
            return f'{root}({",".join([argument.__repr__() for argument in self.arguments])})'

        elif is_unary(root):
            return f'{root}{self.first.__repr__()}'

        elif is_binary(root):
            return f'({self.first.__repr__()}{root}{self.second.__repr__()})'

        else:
            assert is_quantifier(root)
            return f'{root}{self.variable}[{self.statement.__repr__()}]'

        # Harris J. Bolus - Task 7.2

    def __eq__(self, other: object) -> bool:
        """Compares the current formula with the given one.

        Parameters:
            other: object to compare to.

        Returns:
            ``True`` if the given object is a `Formula` object that equals the
            current formula, ``False`` otherwise.
        """
        return isinstance(other, Formula) and str(self) == str(other)

    def __ne__(self, other: object) -> bool:
        """Compares the current formula with the given one.

        Parameters:
            other: object to compare to.

        Returns:
            ``True`` if the given object is not a `Formula` object or does not
            equal the current formula, ``False`` otherwise.
        """
        return not self == other

    def __hash__(self) -> int:
        return hash(str(self))

    @staticmethod
    def _parse_prefix(string: str, debug: bool = False) -> Tuple[Formula, str]:
        """Parses a prefix of the given string into a formula.

        Parameters:
            string: string to parse, which has a prefix that is a valid
                representation of a formula.

        Returns:
            A pair of the parsed formula and the unparsed suffix of the string.
            If the given string has as a prefix a term followed by an equality
            followed by a constant name (e.g., ``'f(y)=c12'``) or by a variable
            name (e.g., ``'f(y)=x12'``), then the parsed prefix will include
            that entire name (and not just a part of it, such as ``'f(y)=x1'``).
        """
        
        sample = string[0]
        
        if is_constant(sample) or is_variable(sample) or is_function(sample):            
            first, suffix = separate_term(string)
            assert suffix[0] == '='
            second, suffix = separate_term(suffix[1:])
            formula = Formula('=', [Term.parse(first), Term.parse(second)])

        elif is_property(sample):
            relation_name, args, suffix = separate_function_or_relation_name(string)
            arg_suffix = args[1:-1]
            arg_list = []

            while arg_suffix:
                arg_prefix, arg_suffix = separate_term(arg_suffix)
                arg_list.append(arg_prefix)
                if arg_suffix and arg_suffix[0] == ',':
                    arg_suffix = arg_suffix[1:]
            formula = Formula(relation_name, [Term._parse_prefix(arg)[0] for arg in arg_list])

        elif is_unary(sample):
            prefix, suffix = Formula._parse_prefix(string[1:])
            formula = Formula('~', prefix)

        elif is_quantifier(sample):
            quantifier = sample
            variable, suffix = separate_term(string[1:])
            statement, suffix = separate_bracketed_formula(suffix)
            
            ### DEBUG ###
            # print(f"> quantifier = {quantifier}")
            # print(f"> variable = {variable}")
            # print(f"> statement[1:-1] = {statement[1:-1]}")
            
            formula = Formula(quantifier, variable, Formula._parse_prefix(statement[1:-1])[0])

        else:
            assert sample == '('
            binary_formula, suffix = separate_bracketed_formula(string)
            first, remaining = Formula._parse_prefix(binary_formula[1:])
            operator, second = separate_operator(remaining)
            formula = Formula(operator, first, Formula._parse_prefix(second)[0])
        return formula, suffix
        # Harris J. Bolus - Task 7.4a

    @staticmethod
    def parse(string: str, debug: bool = False) -> Formula:
        """Parses the given valid string representation into a formula.

        Parameters:
            string: string to parse.

        Returns:
            A formula whose standard string representation is the given string.
        """
        formula = Formula._parse_prefix(string)[0]
        if debug: print(f"> formula = {formula}")
        assert string == str(formula), print(f'Ensure that the string {string} is a well-formed formula')
        return formula
        # Harris J. Bolus - Task 7.4b

    def constants(self) -> Set[str]:
        """Finds all constant names in the current formula.
        Returns:
            A set of all constant names used in the current formula.
        """
        root = self.root
        if is_quantifier(root):
            return Formula.constants(self.statement)

        elif is_unary(root):
            return Formula.constants(self.first)

        elif is_binary(root):
            return Formula.constants(self.first) | Formula.constants(self.second)

        elif is_equality(root) or is_property(root):
            constants = set()
            for argument in self.arguments:
                constants = constants | Term.constants(argument)
            return constants
        # Harris J. Bolus - Task 7.6a

    def variables(self) -> Set[str]:
        """Finds all variable names in the current formula.

        Returns:
            A set of all variable names used in the current formula.
        """
        root = self.root
        if is_quantifier(root):
            return Formula.variables(self.statement) | {self.variable}

        elif is_unary(root):
            return Formula.variables(self.first)

        elif is_binary(root):
            return Formula.variables(self.first) | Formula.variables(self.second)

        elif is_equality(root) or is_property(root):
            variables = set()
            for argument in self.arguments:
                variables = variables | Term.variables(argument)
            return variables
        # Harris J. Bolus - Task 7.6b

    def free_variables(self) -> Set[str]:
        """Finds all variable names that are free in the current formula.

        Returns:
            A set of every variable name that is used in the current formula not
            only within a scope of a quantification on that variable name.
        """
        root = self.root
        if is_quantifier(root):
            free_variables = Formula.free_variables(self.statement) - {self.variable}
            return free_variables

        elif is_unary(root):
            return Formula.free_variables(self.first)

        elif is_binary(root):
            return Formula.free_variables(self.first) | Formula.free_variables(self.second)

        elif is_equality(root) or is_property(root):
            free_variables = set()
            for argument in self.arguments:
                free_variables = free_variables | Term.variables(argument)
            return free_variables
        # Harris J. Bolus - Task 7.6c

    def bound_variables(self) -> Set[str]:
        """Finds all variable names that are quantified in the current formula.

        Returns:
            A set of every variable name that is used in the current formula
            within a scope of a quantification on that variable name.
        """
        root = self.root
        if is_quantifier(root):
            return {self.variable} | self.statement.bound_variables()

        elif is_unary(root):
            return Formula.bound_variables(self.first)

        elif is_binary(root):
            return Formula.bound_variables(self.first) | Formula.bound_variables(self.second)

        elif is_equality(root) or is_property(root):
            return set()

        # Personal task

    def functions(self) -> Set[Tuple[str, int]]:
        """Finds all function names in the current formula, along with their
        arities.

        Returns:
            A set of pairs of function name and arity (number of arguments) for
            all function names used in the current formula.
        """
        root = self.root
        if is_quantifier(root):
            return Formula.functions(self.statement)

        elif is_unary(root):
            return Formula.functions(self.first)

        elif is_binary(root):
            return Formula.functions(self.first) | Formula.functions(self.second)

        elif is_equality(root) or is_property(root):
            functions = set()
            for argument in self.arguments:
                functions = functions | Term.functions(argument)
            return functions
        # Harris J. Bolus - Task 7.6d

    def properties(self) -> Set[Tuple[str, int]]:
        """Finds all property names in the current formula, along with their
        arities.

        Returns:
            A set of pairs of property name and arity (number of arguments) for
            all property names used in the current formula.
        """
        root = self.root
        if is_property(root):
            return {(root, len(self.arguments))}

        elif is_quantifier(root):
            return Formula.properties(self.statement)

        elif is_unary(root):
            return Formula.properties(self.first)

        elif is_binary(root):
            return Formula.properties(self.first) | Formula.properties(self.second)

        return set()
        # Harris J. Bolus - Task 7.6e

    def quantifiers(self) -> Set[Tuple[str, str]]:
        """Finds all quantifiers in the current formula.

        Returns:
            A set of tuples of every quantifier with its associated variable name that is used in the current formula.
        """
        root = self.root
        if is_quantifier(root):
            return {(root, self.variable)} | self.statement.quantifiers()

        elif is_unary(root):
            return Formula.quantifiers(self.first)

        elif is_binary(root):
            return Formula.quantifiers(self.first) | Formula.quantifiers(self.second)

        elif is_equality(root) or is_property(root):
            return set()
        # personal task

    def __len__(self) -> int:
        return len(self.constants()) + len(self.variables()) + len(self.quantifiers()) + len(self.functions()) + len(self.properties())
        # personal task

    def substitute(self, substitution_map: Mapping[str, Term],
                   forbidden_variables: AbstractSet[str] = frozenset()) -> \
            Formula:
        """Substitutes in the current formula, each constant name `construct` or
        free occurrence of variable name `construct` that is a key in
        `substitution_map` with the term `substitution_map[construct]`.

        Parameters:
            substitution_map: mapping defining the substitutions to be
                performed.
            forbidden_variables: variable names not allowed in substitution
                terms.

        Returns:
            The formula resulting from performing all substitutions. Only
            constant name and variable name occurrences originating in the
            current formula are substituted (i.e., those originating in one of
            the specified substitutions are not subjected to additional
            substitutions).

        Raises:
            ForbiddenVariableError: If a term that is used in the requested
                substitution contains a variable name from `forbidden_variables`
                or a variable name occurrence that becomes bound when that term
                is substituted into the current formula.

        Examples:
            >>> Formula.parse('Ay[x=c]').substitute(
            ...     {'c': Term.parse('plus(d,x)'), 'x': Term.parse('c')}, {'z'})
            Ay[c=plus(d,x)]

            >>> Formula.parse('Ay[x=c]').substitute(
            ...     {'c': Term.parse('plus(d,z)')}, {'z'})
            Traceback (most recent call last):
              ...
            predicates.syntax.ForbiddenVariableError: z

            >>> Formula.parse('Ay[x=c]').substitute(
            ...     {'c': Term.parse('plus(d,y)')})
            Traceback (most recent call last):
              ...
            predicates.syntax.ForbiddenVariableError: y
        """
        for construct in substitution_map:
            assert is_constant(construct) or is_variable(construct)
        for variable in forbidden_variables:
            assert is_variable(variable)

        if not substitution_map:
            return self
        
        if not set(substitution_map.keys()) & (self.variables() | self.constants()):
            return self
        
        if sinners:= set.union(*[value.variables() for value in substitution_map.values()]) & forbidden_variables:
            raise ForbiddenVariableError(sinners.pop())

        if str(self) in substitution_map:
            formula = substitution_map[str(self)]
        else:
            root = self.root
            if is_unary(root):
               formula = Formula(root,
                        self.first.substitute(substitution_map, forbidden_variables))

            elif is_binary(root):
                formula = Formula(root,
                        self.first.substitute(substitution_map, forbidden_variables),
                        self.second.substitute(substitution_map, forbidden_variables))

            elif is_property(root) or is_equality(root):
                formula = Formula(root,
                        [argument.substitute(substitution_map, forbidden_variables) for argument in self.arguments])

            else:
                forbidden_variables = set(forbidden_variables) | {self.variable}
                new_substitution_map = {key:substitution_map[key] for key in substitution_map if not key == self.variable}
                if new_substitution_map:
                    formula = Formula(root,
                            self.variable,
                            self.statement.substitute(new_substitution_map, forbidden_variables))
                else:
                    formula = self
        return formula
        # Harris J. Bolus - Task 9.2

    def propositional_skeleton(self, substitution_map=None) -> Tuple[PropositionalFormula,
                                              Mapping[str, Formula]]:
        """Computes a propositional skeleton of the current formula.

        Returns:
            A pair. The first element of the pair is a propositional formula
            obtained from the current formula by substituting every (outermost)
            subformula that has a relation name, equality, or quantifier at its
            root with a propositional variable name, consistently such that
            multiple identical such (outermost) subformulas are substituted with
            the same propositional variable name. The propositional variable
            names used for substitution are obtained, from left to right
            (considering their first occurrence), by calling
            `next(~logic_utils.fresh_variable_name_generator)`.
            The second element of the pair is a mapping from each propositional
            variable name to the subformula for which it was substituted.

        Examples:
            >>> formula = Formula.parse('((Ax[x=7]&x=7)|(~Q(y)->x=7))')
            >>> formula.propositional_skeleton()
            (((z1&z2)|(~z3->z2)), {'z1': Ax[x=7], 'z2': x=7, 'z3': Q(y)})
            >>> formula.propositional_skeleton()
            (((z4&z5)|(~z6->z5)), {'z4': Ax[x=7], 'z5': x=7, 'z6': Q(y)})
        """
        if not substitution_map:
            substitution_map = dict()
        root = self.root
        if is_unary(root):
            first, substitution_map = self.first.propositional_skeleton(substitution_map)
            formula = PropositionalFormula(root, first)

        elif is_binary(root):
            first, substitution_map = self.first.propositional_skeleton(substitution_map)
            if self.second in substitution_map.values():
                for _tuple in substitution_map.items():
                    if self.second in _tuple:
                        second = PropositionalFormula.parse(_tuple[0])
                        break
            else:
                second, substitution_map2 = self.second.propositional_skeleton(substitution_map)
                substitution_map.update(substitution_map2)
            formula = PropositionalFormula(root, first, second)

        elif is_property(root) or is_equality(root) or is_quantifier(root):
            if self in substitution_map.values():
                for _tuple in substitution_map.items():
                    if self in _tuple:
                        formula = PropositionalFormula(_tuple[0])
                        break
            else:
                variable = next(fresh_variable_name_generator)
                substitution_map[variable] = self
                formula = PropositionalFormula.parse(variable)
        return formula, substitution_map
        # Harris J. Bolus - Task 9.8

    @staticmethod
    def from_propositional_skeleton(skeleton: PropositionalFormula,
                                    substitution_map: Mapping[str, Formula]) \
            -> Formula:
        """Computes a predicate-logic formula from a propositional skeleton and
        a substitution map.

        Arguments:
            skeleton: propositional skeleton for the formula to compute,
                containing no constants or operators beyond '~', '->',
                '|', '&', '+', '<->', '-|', and '-&'.
            substitution_map: mapping from each propositional variable name of
                the given propositional skeleton to a predicate-logic formula.

        Returns:
            A predicate-logic formula obtained from the given propositional
            skeleton by substituting each propositional variable name with the
            formula mapped to it by the given map.

        Examples:
            >>> Formula.from_propositional_skeleton(
            ...     PropositionalFormula.parse('((z1&z2)|(~z3->z2))'),
            ...     {'z1': Formula.parse('Ax[x=7]'), 'z2': Formula.parse('x=7'),
            ...      'z3': Formula.parse('Q(y)')})
            ((Ax[x=7]&x=7)|(~Q(y)->x=7))

            >>> Formula.from_propositional_skeleton(
            ...     PropositionalFormula.parse('((z9&z2)|(~z3->z2))'),
            ...     {'z2': Formula.parse('x=7'), 'z3': Formula.parse('Q(y)'),
            ...      'z9': Formula.parse('Ax[x=7]')})
            ((Ax[x=7]&x=7)|(~Q(y)->x=7))
        """
        for operator in skeleton.operators():
            assert is_unary(operator) or is_binary(operator)
        for variable in skeleton.variables():
            assert variable in substitution_map

        root = skeleton.root
        if is_propositional_variable(root) and root in substitution_map:
            return substitution_map[root]
        else:
            if is_unary(root):
               return Formula(root, Formula.from_propositional_skeleton(skeleton.first, substitution_map))
            elif is_binary(root):
                return Formula(root,
                    Formula.from_propositional_skeleton(skeleton.first, substitution_map),
                    Formula.from_propositional_skeleton(skeleton.second, substitution_map))

        # Harris J. Bolus - Task 9.10




# ===== MODEL SEMANTICS

#: A generic type for a objects element in a model.
T = TypeVar('T')

@frozen
class Model(Generic[T]):
    """An immutable model for predicate-logic constructs.

    Attributes:
        objects (`~typing.FrozenSet`\\[`T`]): the set of elements to which
            terms can be evaluated and over which quantifications are defined.
        constant_interpretations (`~typing.Mapping`\\[`str`, `T`]): mapping from
            each constant name to the objects element to which it evaluates.
        property_arities (`~typing.Mapping`\\[`str`, `int`]): mapping from
            each relation name to its arity, or to ``-1`` if the relation is the
            empty relation.
        property_interpretations (`~typing.Mapping`\\[`str`, `~typing.AbstractSet`\\[`~typing.Tuple`\\[`T`, ...]]]):
            mapping from each n-ary relation name to argument n-tuples (of
            objects elements) for which the relation is true.
        function_arities (`~typing.Mapping`\\[`str`, `int`]): mapping from
            each function name to its arity.
        function_interpretations (`~typing.Mapping`\\[`str`, `~typing.Mapping`\\[`~typing.Tuple`\\[`T`, ...], `T`]]):
            mapping from each n-ary function name to the mapping from each
            argument n-tuple (of objects elements) to the objects element that
            the function outputs given these arguments.
    """
    objects: FrozenSet[T]
    constant_interpretations: Mapping[str, T]
    property_arities: Mapping[str, int]
    property_interpretations: Mapping[str, AbstractSet[Tuple[T, ...]]]
    function_arities: Mapping[str, int]
    function_interpretations: Mapping[str, Mapping[Tuple[T, ...], T]]

    def __init__(self, objects: AbstractSet[T],
                 constant_interpretations: Mapping[str, T],
                 property_interpretations:
                 Mapping[str, AbstractSet[Tuple[T, ...]]],
                 function_interpretations:
                 Mapping[str, Mapping[Tuple[T, ...], T]] = frozendict()):
        """Initializes a `Model` from its objects and constant, relation, and
        function name interpretations.

        Parameters:
            objects: the set of elements to which terms are to be evaluated
                and over which quantifications are to be defined.
            constant_interpretations: mapping from each constant name to a
                objects element to which it is to be evaluated.
            property_interpretations: mapping from each relation name that is to
                be the name of an n-ary relation, to the argument n-tuples (of
                objects elements) for which the relation is to be true.
            function_interpretations: mapping from each function name that is to
                be the name of an n-ary function, to a mapping from each
                argument n-tuple (of objects elements) to a objects element
                that the function is to output given these arguments.
        """
        for constant in constant_interpretations:
            assert is_constant(constant), print(f'{constant} is not a valid constant name')
            assert constant_interpretations[constant] in objects, print(f'the constant {constant_interpretations[constant]} is not in the domain')
        property_arities = {}
        for relation in property_interpretations:
            assert is_property(relation), print(f'{relation} is not a valid relation')
            relation_interpretation = property_interpretations[relation]
            if len(relation_interpretation) == 0:
                arity = -1 # any
            else:
                some_arguments = next(iter(relation_interpretation))
                arity = len(some_arguments)
                for arguments in relation_interpretation:
                    assert len(arguments) == arity
                    for argument in arguments:
                        assert argument in objects
            property_arities[relation] = arity
        function_arities = {}
        for function in function_interpretations:
            assert is_function(function), print(f'{function} is not a valid function. Function names must begin with a lowercase letter f-s and must be alphanumeric.')
            function_interpretation = function_interpretations[function]
            assert len(function_interpretation) > 0
            some_argument = next(iter(function_interpretation))
            arity = len(some_argument)
            assert arity > 0
            assert len(function_interpretation) <= len(objects)**arity
            for arguments in function_interpretation:
                assert len(arguments) == arity
                for argument in arguments:
                    ## print(argument, objects) ### DEBUG ###
                    assert argument in objects
                assert function_interpretation[arguments] in objects
            function_arities[function] = arity

        self.objects = frozenset(objects)
        self.constant_interpretations = frozendict(constant_interpretations)
        self.property_arities = frozendict(property_arities)
        self.property_interpretations = \
            frozendict({relation: set(property_interpretations[relation])
                        for relation in property_interpretations})
        self.function_arities = frozendict(function_arities)
        self.function_interpretations = \
            frozendict({function: frozendict(function_interpretations[function])
                        for function in function_interpretations})
        self.max_cache_size = 100
        self.formula_cache = {}


    def __repr__(self) -> str:
        """Computes a string representation of the current model.

        Returns:
            A string representation of the current model.
        """
        return 'Objects=' + str(self.objects) + \
               '; Constant Interpretations=' + \
               str(self.constant_interpretations) + \
               '; Property Interpretations=' + \
               str(self.property_interpretations) + \
               ('; Function Interpretations=' + \
                str(self.function_interpretations)
                if len(self.function_interpretations) > 0 else '')

    def evaluate_term(self, term: Term,
                      assignment: Mapping[str, T] = frozendict()) -> Union[T, None]:
        """Calculates the value of the given term in the current model under the
        given assignment of values to variable names.

        Parameters:
            term: term to calculate the value of, for the constant and function
                names of which the current model has interpretations.
            assignment: mapping from each variable name in the given term to a
                objects element to which it is to be evaluated.

        Returns:
            The value (in the objects of the current model) of the given
            term in the current model under the given assignment of values to
            variable names.
        """
        if not term.constants().issubset(self.constant_interpretations.keys()):
            return None
        assert term.variables().issubset(assignment.keys()), \
            f'variables in term are {term.variables()}, assignment includes {assignment.keys()}'
        for function, arity in term.functions():
            if function not in self.function_interpretations or \
               self.function_arities[function] != arity:
                return None
        
        root = term.root
        if is_constant(root):
            result = self.constant_interpretations[root]
        elif is_variable(root):
            result = assignment[root]
        elif is_function(root):
            result = self.function_interpretations[root][tuple(self.evaluate_term(argument, assignment) for argument in term.arguments)]
        
        return result
        # Harris J. Bolus - Task 7.7
        
    def evaluate_formula(self, formula: Formula,
                         assignment: Mapping[str, T] = frozendict()) -> Union[bool, None]:
        if not formula.constants().issubset(self.constant_interpretations.keys()):
            return None
        assert formula.free_variables().issubset(assignment.keys()), \
            f'in the formula {formula}, formula.free_variables() is {formula.free_variables()}, assignment.keys() is {assignment.keys()}'
        for function, arity in formula.functions():
            if function not in self.function_interpretations or \
               self.function_arities[function] != arity:
                return None
        for property_name, arity in formula.properties():
            if property_name not in self.property_interpretations or \
               self.property_arities[property_name] not in {-1, arity}:
                return None

        key = (formula, frozenset(assignment.items()))
        cache = self.formula_cache
        if key in cache:
            return cache[key]
        if len(cache) > self.max_cache_size:
            cache.pop(next(iter(cache)))
            
        root = formula.root
        if is_equality(root):
            result = self.evaluate_term(formula.arguments[0], assignment) == self.evaluate_term(formula.arguments[1], assignment)
        elif is_property(root):
            result = tuple(self.evaluate_term(argument, assignment) for argument in formula.arguments) in self.property_interpretations[root]
        elif is_unary(root):
            result = not self.evaluate_formula(formula.first, assignment)
        elif is_binary(root):
            if root == '&':
                result = self.evaluate_formula(formula.first, assignment) and self.evaluate_formula(formula.second, assignment)
            elif root == '|':
                result = self.evaluate_formula(formula.first, assignment) or self.evaluate_formula(formula.second, assignment)
            elif root == '->':
                if not self.evaluate_formula(formula.first, assignment):
                    result = True
                else:
                    result = self.evaluate_formula(formula.second, assignment)
            elif root == '-&':
                result = not (self.evaluate_formula(formula.first, assignment) and self.evaluate_formula(formula.second, assignment))
            elif root == '-|':
                result = not (self.evaluate_formula(formula.first, assignment)) and (not self.evaluate_formula(formula.second, assignment))
            elif root == '+':
                result = self.evaluate_formula(formula.first, assignment) != self.evaluate_formula(formula.second, assignment)
            elif root == '<->':
                result = self.evaluate_formula(formula.first, assignment) == self.evaluate_formula(formula.second, assignment)
        
        elif is_quantifier(root):
            variable = formula.variable
            new_assignments = ({variable: value} for value in self.objects)
            truth_values = (self.evaluate_formula(formula.statement, {**assignment, **new_assignment}) for new_assignment in new_assignments)
            if root == 'A':
                result = all(truth_values)
            else:
                result = any(truth_values)
                
        cache[key] = result
        return result
        # Harris J. Bolus - Task 7.8

    def find_assignments(self, formula: Formula, assignment: Mapping[str, T] = frozendict(), value: bool = True) -> Set[Formula]:
        """Returns a generator object of assignments for which the formula is true in the model"""
        
        assert is_quantifier(formula.root), print(f'{formula} is not quantified')
        variable = formula.variable
        new_assignments = ({variable:value} for value in self.objects)
        truth_values = (({**assignment, **new_assignment}, self.evaluate_formula(formula.statement, {**assignment, **new_assignment})) for new_assignment in new_assignments)
        if value:
            return [i[0] for i in truth_values if i[1]]
        else:
            return [i[0] for i in truth_values if not i[1]] #only gets the first assignment
        # Personal task

    def is_model_of(self, formulas: AbstractSet[Formula]) -> bool:
        """Checks if the current model is a model of the given formulas.

        Parameters:
            formulas: formulas to check, for the constant, function, and
                relation names of which the current model has interpretations.

        Returns:
            ``True`` if each of the given formulas evaluates to true in the
            current model under any assignment of elements from the objects of
            the current model to the free occurrences of variable names in that
            formula, ``False`` otherwise.
        """
        for formula in formulas:
            assert formula.constants().issubset(
                self.constant_interpretations.keys())
            for function,arity in formula.functions():
                assert function in self.function_interpretations and \
                       self.function_arities[function] == arity
            for property_name, arity in formula.properties():
                assert property_name in self.property_interpretations and \
                       self.property_arities[property_name] in {-1, arity}
        new_formulas = set()
        for formula in formulas:
            for free_variable in formula.free_variables():
                formula = Formula('A', free_variable, formula)
            new_formulas.add(formula)
        return all(self.evaluate_formula(formula) for formula in new_formulas)
        # Harris J. Bolus - Task 7.9







# def is_abstract(string: str) -> bool:
    # return re.search('^(\^\w+\s)+\.', string) != None

# class Expression:
    # """An expression of information associated with some qualitative-semantic logical content.

    # Attributes:
        # input (`str`):                  Input string to generate the `Expression` object
        # symbol (`Term`,`Formula`):      Symbolic formula representing the logical expression.

    # """
    
    # def __init__(self, _input: str):
        # """Initializes an `Expression` object from specified input string.

        # Parameters:
            # _input: string encoding of the formulaic representation of an expression.
        # """
        # self.input = _input
        
        # if is_term(_input): # a-e, t-z
            # self.symbol = Term.parse(_input)
        # elif _input[0] == _GREEKS_['lambda']: # ^x, ^phi
            # self.symbol = _input
        # else:        
            # try:
                # self.symbol = Formula.parse(_input)
                
            # except:          
                # self.symbol = None
                # raise ValueError("Input must be a valid logical expression!")
                    
       
       
    # @memoized_parameterless_method
    # def __repr__(self) -> str:
        # """Computes the string representation of the expression.

        # Returns:
            # The standard string representation of the expression.
        # """
        
        # return(f"<Expression>: {convert_greeks(self.symbol.__repr__()) }") #if self.symbol else convert_greeks(self.input)
        


# class Entity(Expression):
    # """A qualitative-semantic logical entity.

    # Attributes:
        # input (`str`):                  Input string to generate the `Entity` object
        # symbol (`Term`):                Symbolic logical term representing the logical entity.

    # """
    
    # def __init__(self, _input: str):
        # """Initializes an `Entity` object from specified input string.

        # Parameters:
            # _input: string encoding of the formulaic representation of an expression.
        # """
        # self.input = _input
        
        # super().__init__(_input)   
       
       
    # @memoized_parameterless_method
    # def __repr__(self) -> str:
        # """Computes the string representation of the entity.

        # Returns:
            # The standard string representation of the entity.
        # """
        
        # return(f"<Entity>: {convert_greeks(str(self.symbol))}")    
        
    # def is_constant(self) -> bool:
        # return(is_constant(str(self.symbol)))  
        
    # def is_variable(self) -> bool:
        # return(is_variable(str(self.symbol)))  
    
 
# class Property(Expression):
    # """A qualitative-semantic logical property.

    # Attributes:
        # input (`str`):                  Input string to generate the `Property` object
        # symbol (`Formula`):             Symbolic logical term representing the logical property.

    # """
    
    # def __init__(self, _input: str, arity: int = 0):
        # """Initializes an `Entity` object from specified input string.

        # Parameters:
            # _input: string encoding of the formulaic representation of an expression.
        # """
        # self.input = _input
        
        # # Note: Functions and relations are two different representational forms of 
        # # logical properties which are recognized by Gonczarowski and Nisan.
        
        # #   - Functions: like f, g, etc.
        # #   - Relations: like P, Q, R, etc.
        
        # # **Note: This one should not use the `Expression` class constructor
        # if is_function(_input) or is_property(_input):
            # self.symbol = (_input, arity) 
        # else:
            # raise ValueError("Input must be a valid logical function (f-s) or relation symbol (F-T, initial as '_')!")

       
       
    # @memoized_parameterless_method
    # def __repr__(self) -> str:
        # """Computes the string representation of the entity.

        # Returns:
            # The standard string representation of the entity.
        # """
        
        # return(f"<Property>: {convert_greeks(str(self.input))}")  


# class Abstract(Expression):
    # """A lambda-abstract designating a functional operation upon symbolic expressions.

    # Attributes:
        # input (`str`):                      String input.
        # params (`List[Expression]`):        Function input(s).
        # operation (`Expression`):           Function output.

    # """
    # def __init__(self, _input):
        # """Initializes an `Abstract` object from specified input parameters.

        # Parameters:
            # _input: 
                    # <str>   string encoding of the formulaic representation of a function like "^x . Man(x)"
                    # <dict>  dict like {'params': `List[Expression]`, 'operation': `Expression`}
        # """
        
        # # <str>
        # if isinstance(_input, str):
            # self.input = _input
            # var_string, op_string = _input.split(' . ', 1)
            
            # ## ----- DEBUGGING
            # ## print(f"var_string = {var_string}, op_string = {op_string}")
            
            # # Variable(s)
            # vars = re.findall('(?<=\^)\w+', var_string)
            # self.params = [Expression(_GREEKS_['lambda']+x) for x in vars]
            
            # # Operation
            # self.operation = Expression(op_string)
        
        
        # # <dict>
        # elif isinstance(_input, dict):
            # if list(_input.keys()) != ['params','operation']:
                # raise ValueError("Invalid input argument for type <dict>! Should be {'params': `List[Expression]`, 'operation': `Expression`}")
            
            # self.input = ' '.join(['^' + str(x) for x in _input['params']]) + ' . ' + str(_input['operation'])
            
            # # Variable(s)
            # self.params = _input['params']
            
            # # Operation
            # self.operation = _input['operation']
            
        # else:
            # raise ValueError("Input for Abstract must be str or dict!")
            
        # self.symbol = (self.params, self.operation)

       
       
    # @memoized_parameterless_method
    # def __repr__(self) -> str:
        # """Computes the string representation of the lambda-abstract.

        # Returns:
            # The standard string representation of the lambda-abstract.
        # """
        # op = convert_greeks(str(self.operation.symbol) if not is_term(self.operation.input) else str(self.operation.input))
        # for conn in ['&','|','<->']:
            # op = op.replace(conn, ' '+conn+' ')
        # op = re.sub(r'(?<!<)->', ' -> ', op)
        
        # return(f"<Abstract>: {' '.join([convert_greeks(str(i.symbol) if i.symbol else str(i.input)) for i in self.params])} . {str(op)}")
    
    
    # def apply(self, arg, debug=False) -> Expression:
        # """
        # Carry out application of a lambda-abstract to an argument, i.e.
        
                        # (^x . M) N --> M[x := N]
        
        # - The carat (^) is used to represent the lambda symbol.
        
        
        # ## Example usage:
        
        # (base-case): (`Abstract`) (`Entity`) -> `Expression` 
            # > f1 = Abstract("^x . Q(x)")
            # > f2 = Entity("x")
            # > f1.apply(f2)  
            
                # ->  <Expression>: Man(a)

        # (1): (`Abstract`) (`Abstract`) -> `Expression` 
            # > f1 = Abstract("^phi . Ex[phi(x)]")
            # > f2 = Abstract("^x . Q(x)")
            # > f1.apply(f2)  
            
                # ->  <Expression>: Ex[Q(x)]
               
        # (2): (`Abstract`) (`Abstract`) -> `Abstract` 
            # > f1 = Abstract("^phi ^psi . Ex[(phi(x)&psi(x))]")
            # > f2 = Entity("^x . P(x)")
            # > f1.apply(f2)  
            
                # ->  <Abstract>: λψ . Ex[(P(x) & ψ(x))]
                
        # (3): (`Abstract`) (`Abstract`)** -> `Expression`  (**with free variables in N)
            # > f1 = Abstract("^phi . Ex[phi(x,y)]")
            # > f2 = Entity("^x . P(x)")
            # > f1.apply(f2)  
            
                # ->  <Expression>: Ex[P(x,y)]
            

        # """
        
        # vars = copy.copy(self.params)
        # M = str(self.operation.symbol) if not is_term(self.operation.input) else str(self.operation.input)
        # if isinstance(arg, Entity) :
            # N = str(arg.symbol)
        # elif (isinstance(arg, Expression) and is_term(arg.input)):
            # N = arg.input
        # elif isinstance(arg, Expression) and not isinstance(arg, Abstract):
            # N = str(arg.symbol)
        # elif isinstance(arg, tuple):
            # N = ','.join([x.input for x in arg])
        # else: 
            # N = str(arg)
        
        # if debug: 
            # print(f"> vars: {vars}")
            # print(f"> M: {M}")
            # print(f"> N: {N}")
        
        
           
        # # Carry out alpha-conversion (if necessary)
        # # - Check for variable conflicts:
        # # - If x is a free variable in N, rename x in lambda x . M to a new variable, say y, to avoid conflicts.
        # # - The function lambda x . M becomes lambda y . M[y := x] where all instances of x in M are replaced with y.
        # if debug: print("[Info] Carrying out alpha-reduction...")
        
        # # Get free variables in the operation
        # # x -> {x}
        # # 'x' -> {x}
        # if isinstance(arg, Entity) or (isinstance(arg, Expression) and is_term(arg.input)): 
            # free_vars = {N}
        # # tuple(x, y) -> {x,y}
        # elif isinstance(arg, tuple): 
            # free_vars = {x.input for x in arg}
        # # Q(x) -> {x}
        # elif not isinstance(arg, Abstract) and isinstance(arg.symbol, Formula):
            # free_vars = {str(x) for x in arg.free_variables()}
        # # ^x . Q(x,y,z) -> {x} # TODO: right now i'm just getting the lambda-abstraction variables. maybe need to check other free_variables in arg.operation.symbol as well?
        # elif isinstance(arg, Abstract):
            # free_vars = {x.input[1:] for x in arg.params} # leave off the lambda symbol
        # # anything else...
        # else:
            # raise ValueError(f"Invalid argument! {str(arg)}")
        # if debug: 
            # print(f"> type(arg): {type(arg)}")
            # print(f"> free_vars: {free_vars}")
        
        # ALPHA_VAR_ORDER = ['x','y','z','u','v','w']
        # ALPHA_EXP_ORDER = ['Phi','Psi','Xi','Zeta','Alpha','Beta','Gamma','Eta']
            
        # # alpha-conversion: 
        # # (lambda x . P(x)) (x) -> (lambda y . P(y) (x) 
        # # (lambda x . P(x)) (lambda x . Q(x)) -> (lambda x . P(x)) (lambda y . Q(y)) 
        # substitutions = []
        # for u in [x.input[1:] for x in vars]: # check all params, leave off the lambda symbol
            # ## print(f">> u = {u}")
            # if u in free_vars: # if the application-variable is present in the argument free variables
                
                # v = u
                # while v in free_vars: # keep incrementing application-variable symbol until it is no longer in the free variables of the expression.
                    # if v in ALPHA_VAR_ORDER:
                        # i = ALPHA_VAR_ORDER.index(v)
                        # v = ALPHA_VAR_ORDER[i+1] # x->y, y->z, etc.
                    # elif v in ALPHA_EXP_ORDER:
                        # i = ALPHA_EXP_ORDER.index(v)
                        # v = ALPHA_EXP_ORDER[i+1] # Phi->Psi, Psi->Xi, etc.
                    # else:
                        # raise RunTimeError(f"Cannot perform further alpha-conversion on variable: {v}")
            
                # substitutions.append((u, v))
                
        # if debug: print(f"[Info] Variable substitutions: {', '.join(['->'.join(x) for x in substitutions])}")
        

        # if len(substitutions) > 0:
            
            # # save the original formula
            # old_formula = str(self)
            
            # for i, j in substitutions:
            
                # # make the substitution in the parameters
                # vars = [Expression(_GREEKS_['lambda']+j) if x.input[1:] == i else x for x in vars] # (drop the lambda)
                # self.params = vars
                
                # if debug: print(f"self.params = {self.params}")
                
                
                # # make the substitution in the operation
                # if is_variable(self.operation.input):
                    # if debug: print("[Info] Operation is Term")
                    # self.operation = Expression(j)
                    # new_formula_str = j
                # else:
                    # if debug: print("[Info] Operation is Formula")
                    # new_formula = self.operation.symbol.substitute({i: Term.parse(j)})
                    # self.operation = Expression(str(new_formula))
                    # new_formula_str = ' '.join(['^' + str(x.input[1:]) for x in self.params]) + ' . ' + str(new_formula)
                    # M = str(new_formula)
                    # if debug: print(f"M = {M}")
                    
                # if debug: print(f"self.operation = {self.operation}")
                
            # self.input = new_formula_str
            # if debug: print(f"self.input = {self.input}")
                

            # if debug: 
                # print(f"[Info] alpha-conversion successful! {old_formula} -> {self}")
        
        # else:
            # if debug: print(f"[Info] No alpha-conversion required for this operation.")
            
        
        
        # # Carry out beta-reduction
        # if debug: print("[Info] Carrying out beta-reduction...")
        
        # # Take the first (outermost) variable in the lambda-abstract to substitute into the operation-formula
        # outer = vars.pop(0)
        # var = outer.input[1:]
        # if debug: print(f"> var: {var}")        
        
        # # # (base-case): (`Abstract`) (`Entity`) -> `Expression`
        # if isinstance(arg, Entity) or (isinstance(arg, Expression) and is_term(arg.input)):
            
            # if debug: 
                # print(f"[Info] (base-case) Argument is an Entity.")
                # print(f"> arg: {arg}")
                # print(f"> arg.input: {arg.input}")
              
            
            # result_str = M.replace(var, N) # M[x := N]
            # if debug: print(f"> result_str: {result_str}")
            
            # if len(vars) == 0: # if there are no more variables left in the lambda-abstract after application, return a Formula
                # return(Expression(result_str))
                    
            # else: # else, i.e. if variables remain, return an Abstract
                # return(Abstract({'params': vars, 'operation': Expression(result_str)}))
                
        
        # # # (1): (`Abstract`) (`Abstract`) -> `Expression`
        # # # (2): (`Abstract`) (`Abstract`) -> `Abstract`
        # elif isinstance(arg, Abstract):
            # if debug: print(f"[Info] (01-02) Argument is an Abstract.")
            
            # # - Go into M : <Formula> and find all instances of var : <str>, apply arg.apply(args of var in M)
            # operation_strings_in_M = re.findall(f'{var}\([a-z,]+\)', M)
            # application_strings = [m.replace(var, f'({N})') for m in operation_strings_in_M]
            # substitutions = list(zip(operation_strings_in_M, application_strings))
            
            # if debug: 
                # print(f"> M: {M}")
                # print(f"> operation_strings_in_M: {operation_strings_in_M}")
                # print(f"> application_strings: {application_strings}")
                # print(f"> substitutions: {substitutions}")
            
            # # - Get argument and rm parentheses
            # application_arg_strings = [m.replace(var, '')[1:-1] for m in operation_strings_in_M] # drop all instances of the application variable in the operation expression in order to get the content of the arguments supplied to the application
            # if debug: 
                # print(f"> application_arg_strings: {application_arg_strings}")
            
            # def get_logic_from_content_between_parentheses(s: str):
                # if re.search(r"\w+(,\w+)+", s): # x, y
                    # return tuple([Term.parse(x) for x in s.split(',')])
                # elif is_variable(s) or is_constant(x): # x
                    # return Term.parse(s)
                # else: # P(x)
                    # return Formula.parse(s)                 
            # application_args = [get_logic_from_content_between_parentheses(x) for x in application_arg_strings] # get logical elements for whatever is in-between the parentheses of the operation being carried out
            # if debug:
                # print(f"> arg: {arg}")
                # print(f"> application_args: {application_args}")
            
            
            # # - Using recursion, implement self.apply() to evaluate the inner expression
            # def handle_application(f, t, t_str):
                # if isinstance(t, tuple):
                    # return copy.copy(f).apply(tuple([Entity(str(t_i)) for t_i in t]), debug=debug) 
                # else:
                    # return copy.copy(f).apply(Expression(t_str), debug=debug) 
                    
            # results = [ handle_application(arg, x, x_str) for x_str, x in list(zip(application_arg_strings, application_args)) ] # x here will be either logical objects like `Term(x)`, `Formula(Px)`, etc. or a tuple of logical entities like (`Term(x)`,`Term(y)`). x_str will be the string form
            # result_strings = [x.input for x in results]
            # if debug: 
                # print(f"> results: {results}")
                # print(f"> result_strings: {result_strings}")
            
            # for operation_string, result_string in list(zip(operation_strings_in_M, result_strings)):
                # M = M.replace(operation_string, result_string)
            # if debug: print(f"> M: {M}")
            
            
            # if debug: print(f"> vars: {vars}")
            
            # # (1) -> `Expression`
            # if len(vars) == 0:
                # if debug: print(f"[Info] (01) Result is an Expression.")
                # result = Expression(M)
                # return(result)
            
            # # (2) -> `Abstract`
            # else:
                # if debug: print(f"[Info] (02) Result is an Abstract.")
                # result = Abstract({'params': vars, 'operation': Expression(M)})
                # return(result)
            
        
        # # # (3): (`Abstract`) tuple[`Entity`] -> `Abstract`
        # elif isinstance(arg, tuple):
            
            # if debug: 
                # print(f"[Info] (3) Argument is a tuple of Entities.")
                # print(f"> M: {M}")
            
            # result_str = M.replace(var, N) # M[x := N]
            # if debug: print(f"> result_str: {result_str}")
            
            # if len(vars) == 0: # if there are no more variables left in the lambda-abstract after application, return a Formula
                # return(Expression(result_str))
                    
            # else: # else, i.e. if variables remain, return an Abstract
                # return(Abstract({'params': vars, 'operation': Expression(result_str)}))
            
            
        
        # else:
            # raise ValueError(f"Invalid arg! {arg}")
            