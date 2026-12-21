package bz

import "sync"

// runParallel calls work(i) for i in [0, n) on up to workers goroutines.
func runParallel(n, workers int, work func(int)) {
	var wg sync.WaitGroup
	next := make(chan int)
	for k := 0; k < workers; k++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				work(i)
			}
		}()
	}
	for i := 0; i < n; i++ {
		next <- i
	}
	close(next)
	wg.Wait()
}
