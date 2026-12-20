# bash completion for program-profiling
_program_profiling_complete() {
  local cur prev cmd
  COMPREPLY=()
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev="${COMP_WORDS[COMP_CWORD-1]}"
  cmd="${COMP_WORDS[1]}"
  local commands="run loads init validate fidelity report benchmark replay outcome-report doctor version completion help"
  if [ "$COMP_CWORD" -eq 1 ]; then
    COMPREPLY=( $(compgen -W "$commands" -- "$cur") )
    return 0
  fi
  local loads
  loads=$(program-profiling loads --names 2>/dev/null)
  case "$cmd" in
    run)
      case "$prev" in
        --load) COMPREPLY=( $(compgen -W "$loads" -- "$cur") ) ;;
        --engine) COMPREPLY=( $(compgen -W "mock multi real" -- "$cur") ) ;;
        --out-dir|--run-id|--api|--model|--j1) COMPREPLY=( $(compgen -f -- "$cur") ) ;;
      esac
      if [ "$COMP_CWORD" -eq 2 ] && [ -z "$prev" ]; then
        COMPREPLY=( $(compgen -W "--load --engine --out-dir --run-id --help" -- "$cur") )
      fi
      ;;
    loads|init)
      if [ "$cmd" = "init" ] && [ "$prev" = "--load" ]; then
        COMPREPLY=( $(compgen -W "$loads" -- "$cur") )
      elif [ "$prev" = "--out" ] || [ "$prev" = "--prefix" ]; then
        COMPREPLY=( $(compgen -f -- "$cur") )
      elif [ "$COMP_CWORD" -eq 2 ]; then
        COMPREPLY=( $(compgen -W "$loads --json --names" -- "$cur") )
      fi
      ;;
    validate|fidelity|report|replay|outcome-report)
      if [ "$prev" = "--run" ] || [ "$prev" = "-r" ]; then
        COMPREPLY=( $(compgen -d -- "$cur") )
      elif [ "$COMP_CWORD" -eq 2 ]; then
        COMPREPLY=( $(compgen -W "--run --events --json --summary --strict --help" -- "$cur") )
      fi
      ;;
    benchmark)
      if [ "$COMP_CWORD" -eq 2 ]; then
        COMPREPLY=( $(compgen -W "list run check update-baseline --help" -- "$cur") )
      fi
      ;;
    doctor)
      COMPREPLY=( $(compgen -W "--json --help" -- "$cur") )
      ;;
    completion)
      COMPREPLY=( $(compgen -W "bash" -- "$cur") )
      ;;
  esac
  return 0
}
complete -F _program_profiling_complete program-profiling
