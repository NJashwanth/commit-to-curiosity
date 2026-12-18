#!/usr/bin/env bash
# A tour of tdiff. Run from the project folder: ./demo/demo.sh
# Set DJANGO=/path/with/Django-5.0,Django-5.1 to add the real-world part.
set -u
cd "$(dirname "$0")/.."
cargo build --release -q
T=target/release/tdiff
W=$(mktemp -d)
say() { printf '\n== %s\n\n' "$*"; }

cat > "$W/old.c" <<'C'
#include <stdio.h>

int square(int x)
{
    return x * x;
}

int cube(int x)
{
    return x * x * x;
}

int main(void)
{
    printf("%d\n", square(3));
    return 0;
}
C
cat > "$W/new.c" <<'C'
#include <stdio.h>

int cube(int x)
{
    return x * x * x;
}

int square(int x)
{
    return x * x;
}

int main(void)
{
    printf("%d %d\n", square(3), cube(2));
    return 0;
}
C

say "1. Two functions swap places: Myers pairs up braces, patience keeps functions whole"
for alg in myers patience; do
    echo "--- $alg"
    $T --hunks --algorithm=$alg "$W/old.c" "$W/new.c"
done

cat > "$W/a.c" <<'C'
void f(void)
{
    if (b) {
        one();
    }

    done();
}
C
cat > "$W/b.c" <<'C'
void f(void)
{
    if (b) {
        two();
    }

    if (b) {
        one();
    }

    done();
}
C
say "2. A block added above a look-alike: the same edit slid two ways"
echo "--- plain sliding (git before 2.14)"
$T --hunks --no-indent-heuristic "$W/a.c" "$W/b.c"
echo "--- indent heuristic (git's default)"
$T --hunks "$W/a.c" "$W/b.c"

say "3. Same answer as git, every algorithm (hunks compared byte for byte)"
for alg in myers minimal patience histogram; do
    if cmp -s <($T --hunks --algorithm=$alg "$W/old.c" "$W/new.c") \
              <(git diff --no-index --no-color --diff-algorithm=$alg "$W/old.c" "$W/new.c" | sed -n '/^@@/,$p'); then
        echo "$alg: identical to git $(git --version | cut -d' ' -f3)"
    else
        echo "$alg: DIFFERENT"
    fi
done

say "4. Patch: write it, move the file under it, apply with an offset"
$T "$W/old.c" "$W/new.c" > "$W/change.patch"
{ printf '/* header added later */\n/* and another line */\n'; cat "$W/old.c"; } > "$W/moved.c"
$T apply "$W/moved.c" "$W/change.patch" > "$W/moved.out"
diff <(tail -n +3 "$W/moved.out") "$W/new.c" > /dev/null && echo "result equals new.c below the two added lines"

printf 'a\nb\nc\nd\ne\n' > "$W/base"
printf 'a\nB\nc\nd\ne\n' > "$W/ours"
printf 'a\nb\nc\nd\nE\n' > "$W/theirs1"
printf 'a\nbee\nc\nd\ne\n' > "$W/theirs2"
say "5. Three-way merge: a clean one, then a conflict in diff3 style"
$T merge -L ours -L base -L theirs "$W/ours" "$W/base" "$W/theirs1"; echo "(exit $?)"
$T merge --diff3 -L ours -L base -L theirs "$W/ours" "$W/base" "$W/theirs2"; echo "(exit $? = conflicts)"

if [ -n "${DJANGO:-}" ]; then
    IFS=, read -r D0 D1 <<< "$DJANGO"
    say "6. Real code: Django 5.0 against 5.1"
    python3 oracle/git_compare.py trees "$D0" "$D1"
    f=tests/gis_tests/test_geoip2.py
    echo
    echo "$f: lines changed by each algorithm (git --minimal = tdiff minimal)"
    $T bench --runs=3 "$D0/$f" "$D1/$f"
fi
rm -rf "$W"
