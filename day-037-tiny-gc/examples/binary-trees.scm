; Binary trees, after the benchmarks game: many short-lived trees of every
; depth while one long-lived tree stays reachable the whole time.
(define (make-tree d)
  (if (= d 0)
      (cons '() '())
      (cons (make-tree (- d 1)) (make-tree (- d 1)))))

(define (check t)
  (if (null? (car t)) 1 (+ 1 (check (car t)) (check (cdr t)))))

(define (pow2 n) (if (= n 0) 1 (* 2 (pow2 (- n 1)))))

(define min-depth 4)
(define max-depth 14)

(display "stretch tree of depth ") (display (+ max-depth 1))
(display "\t check: ") (display (check (make-tree (+ max-depth 1)))) (newline)

(define long-lived (make-tree max-depth))

(let loop ((d min-depth))
  (when (<= d max-depth)
    (let ((iterations (pow2 (+ (- max-depth d) min-depth))))
      (let inner ((i 0) (sum 0))
        (if (< i iterations)
            (inner (+ i 1) (+ sum (check (make-tree d))))
            (begin (display iterations) (display "\t trees of depth ") (display d)
                   (display "\t check: ") (display sum) (newline)))))
    (loop (+ d 2))))

(display "long lived tree of depth ") (display max-depth)
(display "\t check: ") (display (check long-lived)) (newline)
