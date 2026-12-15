; The case generational collection is made for: a large structure that
; lives for the whole run, and a stream of short computations beside it.
(define (build n)
  (let loop ((i 0) (acc '()))
    (if (= i n) acc (loop (+ i 1) (cons (vector i (* i i) (list i)) acc)))))

(define cache (list->vector (build 60000)))   ; about 6.7 MB that never dies

(define (lookup i) (vector-ref (vector-ref cache (- 59999 i)) 1))

(define (work seed)
  ; builds and drops a few thousand pairs
  (let loop ((i 0) (acc '()))
    (if (= i 2000)
        (apply + (map (lambda (x) (modulo x 97)) acc))
        (loop (+ i 1) (cons (lookup (modulo (+ seed (* i 31)) 60000)) acc)))))

(let loop ((round 0) (total 0))
  (if (< round 300)
      (loop (+ round 1) (+ total (work round)))
      (begin (display "total: ") (display total) (newline))))
(display "cache intact: ")
(display (equal? (vector-ref cache 123) (vector (- 59999 123) (* (- 59999 123) (- 59999 123)) (list (- 59999 123)))))
(newline)
