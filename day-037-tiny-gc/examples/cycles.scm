; Cyclic structures: a circular list, a doubly linked ring and a graph,
; built with set-car! and set-cdr!, then walked after collections.
(define (circular n)
  (let ((l (iota n)))
    (set-cdr! (last-pair l) l)
    l))

(define (take-n l n)
  (if (= n 0) '() (cons (car l) (take-n (cdr l) (- n 1)))))

; A ring node is #(value prev next).
(define (make-ring n)
  (let ((first (vector 0 #f #f)))
    (vector-set! first 1 first)
    (vector-set! first 2 first)
    (let loop ((i 1) (last first))
      (if (= i n)
          first
          (let ((node (vector i last first)))
            (vector-set! last 2 node)
            (vector-set! first 1 node)
            (loop (+ i 1) node))))))

(define (walk node steps dir)
  (let loop ((node node) (steps steps) (sum 0))
    (if (= steps 0) sum (loop (vector-ref node dir) (- steps 1) (+ sum (vector-ref node 0))))))

(define c (circular 7))
(define ring (make-ring 10000))
(gc)
(display (take-n c 16)) (newline)
(display "forward sum: ") (display (walk ring 25000 2)) (newline)
(display "backward sum: ") (display (walk ring 25000 1)) (newline)

; Many short-lived rings: garbage that is all cycles.
(let loop ((i 0) (total 0))
  (if (< i 300)
      (loop (+ i 1) (+ total (walk (make-ring 200) 400 2)))
      (begin (display "temporary rings: ") (display total) (newline))))
(gc)
(display "ring still whole: ") (display (= (walk ring 10000 2) (walk ring 10000 1))) (newline)
