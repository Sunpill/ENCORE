package main

import (
    "flag"
    "fmt"
    "path/filepath"
    "strings"
    "example.com/private-search/graphann"
)

func main() {
    input:=flag.String("input","","fvecs input")
    n:=flag.Int("n",0,"documents")
    flag.Parse()
    x,err:=graphann.LoadFloat32Matrix(*input,*n,192)
    if err!=nil {panic(err)}
    base:=strings.TrimSuffix(filepath.Base(*input),filepath.Ext(*input))+fmt.Sprintf("_%d_192_32",*n)
    graph:=graphann.BuildGraph(*n,192,32,x,filepath.Dir(*input),base)
    if err=graphann.SaveGraphToFile(filepath.Join(filepath.Dir(*input),base+"_graph.npy"),graph);err!=nil {panic(err)}
}
